#!/usr/bin/env python3
"""
CadGeoH2-v5: Single-Pipeline Unseen 2D Object Detection Engine for BOP-Industrial Track 11.

Original CAD-Only Architecture (ZERO GroundingDINO / ZERO LLMDet):
  1. DisjointNeg + HeightMapSettle + DA-RGBN H2-DETR-X (last.pth, 736x960 4:3, ~36-54 ms).
  2. GeoBox 3D metric pre-filter + Pre-SAM2 same-class soft-dedup + SAM2.1-B mask refinement +
     vectorized GPU one-sided surface normals + dual-axis 3D PCA extent + 3D depth-boundary prominence.
  3. Top-M fast calibrated DINOv3-Large (648-view sd2_ip4_norm) RGB + Surface-Normal joint
     multi-class prototype verification + SelfBg-Contrast (4x3 adaptive background-cell suppression).
  4. Mask-guided box refinement + Top-2 joint class emission + Gaussian Soft-NMS.

Outputs strict BOP22 pure-bbox JSON (no segmentation key) with honest synchronized GPU runtime.
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as T
from PIL import Image
from tqdm import tqdm

from cadgeoh2.paths import ensure_third_party_on_path, get_bop_path, get_cache_dir, resolve_sam_path

ensure_third_party_on_path(need_h2=True, need_bop=True)
from engine.core import YAMLConfig
from bop_toolkit_lib import dataset_params, inout

from cadgeoh2.geometry_and_dino import (
    DinoEncoder,
    TanimotoMuseScorer,
    depth_to_normal_rgb_gpu,
    geom3d_weights,
    gpu_mask_geom_stats,
    gpu_square_crops,
    load_bop_targets,
    resolve_image_paths,
    to_uint8_rgb,
)


@torch.inference_mode()
def fast_topm_score(scorer: TanimotoMuseScorer, query: dict, top_m: int = 4, fallback_discount: float = 0.85) -> torch.Tensor:
    N = query["cls"].shape[0]
    C, V = scorer.C, scorer.V
    sem_cos = (F.normalize(query["cls"], dim=-1) @ scorer.semantic).reshape(N, C, V)

    def tanimoto(q, r, r_sq):
        dot = q @ r.T
        denom = (q.square().sum(-1, keepdim=True) + r_sq - dot).clamp_min(1e-6)
        return (dot / denom).reshape(N, C, V)

    per_view = 0.5 * (tanimoto(query["cls"], scorer.ref_cls, scorer.sq_cls) + tanimoto(query["gem"], scorer.ref_gem, scorer.sq_gem))
    g_max = per_view.amax(dim=-1)
    m = min(top_m, C)
    cand_c = torch.topk(g_max, k=m, dim=-1).indices

    pv_m = torch.gather(per_view, 1, cand_c.unsqueeze(-1).expand(N, m, V))
    sc_m = torch.gather(sem_cos, 1, cand_c.unsqueeze(-1).expand(N, m, V))
    topk_v = torch.topk(pv_m, k=scorer.global_views, dim=-1).indices
    sel_v = torch.cat([topk_v, sc_m.argmax(dim=-1, keepdim=True)], dim=-1)

    q_pat = query["patches"]
    q_cnt = query["valid"].sum(dim=-1).clamp_min(1).float()
    out = g_max.clone() * fallback_discount
    bs = 16
    for s in range(0, N, bs):
        e = min(s + bs, N)
        c_idx = cand_c[s:e].unsqueeze(-1).expand(e - s, m, sel_v.shape[-1])
        ref_p = scorer.t_patches[c_idx, sel_v[s:e]]
        sim = torch.einsum("bpd,bmkqd->bmkpq", q_pat[s:e], ref_p)
        loc = (sim.amax(dim=-1).float().sum(dim=-1) / q_cnt[s:e, None, None]).clamp(0.0, 1.0)
        gg = torch.gather(pv_m[s:e], -1, sel_v[s:e])
        comb_m = (scorer.global_weight * gg + (1.0 - scorer.global_weight) * loc).amax(dim=-1)
        out[s:e].scatter_(1, cand_c[s:e], comb_m)
    return out


@torch.inference_mode()
def compute_geobox_matrix(boxes_xyxy: torch.Tensor, depth_ds: torch.Tensor, fx: float, fy: float, ds: int, diams_np: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return (geo_box [K, C], z_fg_arr [K]) using downsampled inner-60% foreground depth."""
    K = boxes_xyxy.shape[0]
    C = len(diams_np)
    geo = np.ones((K, C), dtype=np.float32)
    z_arr = np.full((K,), -1.0, dtype=np.float32)
    if depth_ds is None or K == 0:
        return geo, z_arr
    Hs, Ws = depth_ds.shape
    b_np = boxes_xyxy.cpu().numpy()
    d_scale = float(ds)
    for i in range(K):
        x1, y1, x2, y2 = b_np[i]
        bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
        cx1 = max(0, int((x1 + 0.20 * bw) / d_scale))
        cy1 = max(0, int((y1 + 0.20 * bh) / d_scale))
        cx2 = min(Ws, max(cx1 + 1, int((x1 + 0.80 * bw) / d_scale)))
        cy2 = min(Hs, max(cy1 + 1, int((y1 + 0.80 * bh) / d_scale)))
        sub = depth_ds[cy1:cy2, cx1:cx2]
        v = sub[sub > 100.0]
        if v.numel() >= 5:
            z_fg = float(torch.quantile(v, 0.25).item())
            z_arr[i] = z_fg
            diag3d = float(np.hypot(bw * z_fg / fx, bh * z_fg / fy))
            rats = diag3d / diams_np
            lo = np.where(rats < 0.72, np.exp(-((0.72 - rats) / 0.18) ** 2), 1.0)
            hi = np.where(rats > 1.55, np.exp(-((rats - 1.55) / 0.30) ** 2), 1.0)
            geo[i] = lo * hi
    return geo, z_arr


@torch.inference_mode()
def compute_3d_prominence_gpu(masks_t: torch.Tensor, depth_t: torch.Tensor, norm_t: torch.Tensor, norm_val_t: torch.Tensor, ds: int = 4):
    """Flag flat-recessed background patches via dilated ring depth contrast & normal variance (<1ms)."""
    K, H, W = masks_t.shape
    Hs, Ws = max(H // ds, 16), max(W // ds, 16)
    m_ds = F.interpolate(masks_t.float().unsqueeze(1), size=(Hs, Ws), mode="nearest")  # [K,1,Hs,Ws]
    d_ds = F.interpolate(depth_t[None, None], size=(Hs, Ws), mode="nearest")[0, 0]     # [Hs,Ws]
    nv_ds = F.interpolate(norm_val_t.float()[None, None], size=(Hs, Ws), mode="nearest")[0, 0] > 0.5
    n_ds = F.interpolate(norm_t[None], size=(Hs, Ws), mode="nearest")[0] * 2.0 - 1.0    # [3,Hs,Ws]

    dil = F.max_pool2d(m_ds, kernel_size=3, stride=1, padding=1)
    dil = F.max_pool2d(dil, kernel_size=3, stride=1, padding=1)
    m_b = m_ds.squeeze(1) > 0.5
    r_b = (dil.squeeze(1) > 0.5) & (~m_b)

    d_val = d_ds > 100.0
    in_m = m_b & d_val[None]
    r_m = r_b & d_val[None]
    in_cnt = in_m.sum(dim=(1, 2)).float()
    r_cnt = r_m.sum(dim=(1, 2)).float()
    in_frac = in_cnt / m_b.sum(dim=(1, 2)).float().clamp_min(1.0)
    r_frac = r_cnt / r_b.sum(dim=(1, 2)).float().clamp_min(1.0)

    z_in = (d_ds[None] * in_m.float()).sum(dim=(1, 2)) / in_cnt.clamp_min(1.0)
    z_ring = (d_ds[None] * r_m.float()).sum(dim=(1, 2)) / r_cnt.clamp_min(1.0)
    dz = z_ring - z_in  # positive = protruding object, negative = recessed hole/background!

    # Normal vector std inside mask (low = flat table/wall/bin floor)
    nm = m_b & nv_ds[None]
    n_cnt = nm.sum(dim=(1, 2)).float().clamp_min(1.0)
    n_mean = (n_ds[None] * nm.unsqueeze(1).float()).sum(dim=(2, 3)) / n_cnt.unsqueeze(1)  # [K,3]
    diff_sq = ((n_ds[None] - n_mean[:, :, None, None]) ** 2).sum(dim=1) * nm.float()
    n_std = (diff_sq.sum(dim=(1, 2)) / n_cnt).clamp_min(0.0).sqrt()

    is_flat_recessed = (in_frac >= 0.25) & (r_frac >= 0.25) & (dz < -5.0) & (n_std < 0.08)
    return dz.cpu().numpy().astype(np.float32), n_std.cpu().numpy().astype(np.float32), is_flat_recessed.cpu().numpy()


@torch.inference_mode()
def mask_tight_boxes_gpu(masks_t: torch.Tensor) -> torch.Tensor:
    K, H, W = masks_t.shape
    out = torch.zeros((K, 4), dtype=torch.float32, device=masks_t.device)
    ys = masks_t.any(dim=2)
    xs = masks_t.any(dim=1)
    y_idx = torch.arange(H, device=masks_t.device)
    x_idx = torch.arange(W, device=masks_t.device)
    for i in range(K):
        yi = y_idx[ys[i]]
        xi = x_idx[xs[i]]
        if yi.numel() > 0 and xi.numel() > 0:
            out[i, 0] = xi[0].float()
            out[i, 1] = yi[0].float()
            out[i, 2] = xi[-1].float() + 1.0
            out[i, 3] = yi[-1].float() + 1.0
    return out


def box_iou_pair(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(a[:, 0], b[:, 0])
    iy1 = np.maximum(a[:, 1], b[:, 1])
    ix2 = np.minimum(a[:, 2], b[:, 2])
    iy2 = np.minimum(a[:, 3], b[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    aa = np.maximum(a[:, 2] - a[:, 0], 0.0) * np.maximum(a[:, 3] - a[:, 1], 0.0)
    ab = np.maximum(b[:, 2] - b[:, 0], 0.0) * np.maximum(b[:, 3] - b[:, 1], 0.0)
    return inter / np.maximum(aa + ab - inter, 1e-6)


def box_iou_1n(b: np.ndarray, bs: np.ndarray) -> np.ndarray:
    ix1 = np.maximum(b[0], bs[:, 0])
    iy1 = np.maximum(b[1], bs[:, 1])
    ix2 = np.minimum(b[2], bs[:, 2])
    iy2 = np.minimum(b[3], bs[:, 3])
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    ab = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    abs_ = np.maximum(bs[:, 2] - bs[:, 0], 0.0) * np.maximum(bs[:, 3] - bs[:, 1], 0.0)
    return inter / np.maximum(ab + abs_ - inter, 1e-6)


def pre_sam_dedup(boxes_np: np.ndarray, pre_sc: np.ndarray, top_cls: np.ndarray, iou_thr: float) -> np.ndarray:
    """Drop redundant same-class boxes with IoU > iou_thr before SAM2 & DINOv3."""
    if iou_thr <= 0.0 or len(boxes_np) <= 1:
        return np.arange(len(boxes_np), dtype=np.int64)
    order = np.argsort(-pre_sc)
    keep = []
    suppressed = np.zeros(len(boxes_np), dtype=bool)
    for ii in range(len(order)):
        if suppressed[ii]:
            continue
        idx = int(order[ii])
        keep.append(idx)
        if ii + 1 >= len(order):
            continue
        rest = order[ii + 1:]
        same = top_cls[rest] == top_cls[idx]
        if not np.any(same):
            continue
        ious = box_iou_1n(boxes_np[idx], boxes_np[rest[same]])
        rest_pos = np.where(same)[0] + (ii + 1)
        suppressed[rest_pos] |= (ious > iou_thr)
    return np.array(keep, dtype=np.int64)


def build_final_dets_for_image(
    sid: int,
    im_id: int,
    det_boxes: np.ndarray,
    mask_boxes: np.ndarray,
    p_k: np.ndarray,
    sim_comb: np.ndarray,
    geo_pca: np.ndarray,
    geo_box: np.ndarray,
    obj_ids: list[int],
    alpha: float,
    beta: float,
    gamma: float,
    rel_w: float,
    rel_temp: float,
    box_blend_w: float,
    same_nms_iou: float,
    cross_nms_iou: float,
    top_k_cls: int,
    top_k_ratio: float,
    conf_thr: float,
    max_dets: int,
    mask_iou_mat: np.ndarray | None = None,
    geo_mode: str = "both",
    soft_nms_iou: float = 0.0,
    soft_nms_sigma: float = 0.35,
    prom_flag: np.ndarray | None = None,
    prom_pen: float = 1.0,
):
    if len(det_boxes) == 0:
        return []
    if rel_w > 0.0:
        z = sim_comb / rel_temp
        z = z - z.max(axis=1, keepdims=True)
        ez = np.exp(z)
        rel = ez / np.maximum(ez.sum(axis=1, keepdims=True), 1e-9)
        proto_cal = (1.0 - rel_w) * sim_comb + rel_w * rel
    else:
        proto_cal = sim_comb

    if geo_mode == "both":
        geo = np.sqrt(np.clip(geo_pca, 1e-6, 1.0) * np.clip(geo_box, 1e-6, 1.0))
    elif geo_mode == "pca":
        geo = np.clip(geo_pca, 1e-6, 1.0)
    elif geo_mode == "box":
        geo = np.clip(geo_box, 1e-6, 1.0)
    else:
        geo = np.ones_like(p_k)

    joint = (np.clip(p_k, 1e-6, 1.0) ** alpha) * (np.clip(proto_cal, 1e-6, 1.0) ** beta) * (geo ** gamma)
    if prom_flag is not None and prom_pen < 1.0:
        mult = np.where(prom_flag, float(prom_pen), 1.0).astype(np.float32)
        joint = joint * mult[:, None]

    if box_blend_w > 0.0 and mask_boxes is not None and len(mask_boxes) == len(det_boxes):
        ious_dm = box_iou_pair(det_boxes, mask_boxes)
        use_b = (ious_dm >= 0.70)[:, None]
        final_boxes = np.where(use_b, (1.0 - box_blend_w) * det_boxes + box_blend_w * mask_boxes, det_boxes)
    else:
        final_boxes = det_boxes

    cands = []
    for i in range(len(final_boxes)):
        ord_c = np.argsort(-joint[i])
        top_sc = float(joint[i, ord_c[0]])
        if top_sc < conf_thr:
            continue
        cands.append([top_sc, int(ord_c[0]), i])
        if top_k_cls >= 2 and len(ord_c) >= 2:
            sc2 = float(joint[i, ord_c[1]])
            if sc2 >= conf_thr and sc2 >= top_k_ratio * top_sc:
                cands.append([sc2, int(ord_c[1]), i])

    if not cands:
        return []

    # Per-class Gaussian Soft-NMS
    if soft_nms_iou > 0.0:
        c_sc = np.array([c[0] for c in cands], dtype=np.float32)
        c_cl = np.array([c[1] for c in cands], dtype=np.int64)
        c_pi = np.array([c[2] for c in cands], dtype=np.int64)
        c_bx = final_boxes[c_pi]
        for cls_id in np.unique(c_cl):
            idxs = np.where(c_cl == cls_id)[0]
            order = idxs[np.argsort(-c_sc[idxs])]
            for a_i in range(len(order)):
                ia = order[a_i]
                if a_i + 1 >= len(order):
                    break
                rest = order[a_i + 1:]
                ious = box_iou_1n(c_bx[ia], c_bx[rest])
                c_sc[rest] *= np.where(ious > soft_nms_iou, np.exp(-(ious * ious) / max(soft_nms_sigma, 1e-4)), 1.0)
        for i in range(len(cands)):
            cands[i][0] = float(c_sc[i])

    cands.sort(key=lambda x: -x[0])

    if same_nms_iou > 0.0:
        kept = []
        suppressed = np.zeros(len(cands), dtype=bool)
        c_cls = np.array([c[1] for c in cands], dtype=np.int64)
        c_idx = np.array([c[2] for c in cands], dtype=np.int64)
        c_boxes = final_boxes[c_idx]
        for i in range(len(cands)):
            if suppressed[i]:
                continue
            kept.append(cands[i])
            if len(kept) >= max_dets:
                break
            if i + 1 >= len(cands):
                continue
            ious = mask_iou_mat[c_idx[i], c_idx[i + 1:]] if mask_iou_mat is not None else box_iou_1n(c_boxes[i], c_boxes[i + 1:])
            thr = np.where(c_cls[i + 1:] == c_cls[i], same_nms_iou, cross_nms_iou)
            suppressed[i + 1:] |= ious > thr
        cands = kept
    else:
        cands = cands[:max_dets]

    out = []
    for sc, ci, pi in cands:
        if sc < conf_thr:
            continue
        x1, y1, x2, y2 = final_boxes[pi]
        bw, bh = float(x2 - x1), float(y2 - y1)
        if bw < 1.0 or bh < 1.0:
            continue
        out.append({
            "scene_id": int(sid),
            "image_id": int(im_id),
            "category_id": int(obj_ids[ci]),
            "bbox": [float(x1), float(y1), bw, bh],
            "score": float(sc),
        })
    return out


def compute_mask_iou_matrix_gpu(masks_t: torch.Tensor, ds: int = 4) -> np.ndarray:
    K, H, W = masks_t.shape
    if K == 0:
        return np.zeros((0, 0), dtype=np.float32)
    ms = F.interpolate(masks_t.float().unsqueeze(1), size=(max(H // ds, 16), max(W // ds, 16)), mode="nearest").squeeze(1).flatten(1)
    areas = ms.sum(dim=1)
    inter = ms @ ms.T
    iou = inter / (areas[:, None] + areas[None, :] - inter).clamp_min(1.0)
    return iou.cpu().numpy().astype(np.float32)


def tanimoto_mat(q: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    q_sq = q.square().sum(-1, keepdim=True)
    r_sq = r.square().sum(-1, keepdim=True).T
    dot = q @ r.T
    return dot / (q_sq + r_sq - dot).clamp_min(1e-6)


def make_global_bg_crops(rgb_t: torch.Tensor, bg_mask_t: torch.Tensor, out_size: int = 256, nx: int = 4, ny: int = 3, min_frac: float = 0.35):
    """Partition image into nx*ny cells and keep cells with >= min_frac background pixels."""
    _, H, W = rgb_t.shape
    crops, masks = [], []
    for iy in range(ny):
        y1 = (iy * H) // ny
        y2 = ((iy + 1) * H) // ny
        for ix in range(nx):
            x1 = (ix * W) // nx
            x2 = ((ix + 1) * W) // nx
            bm = bg_mask_t[y1:y2, x1:x2]
            if float(bm.float().mean().item()) < min_frac:
                continue
            sub_rgb = rgb_t[:, y1:y2, x1:x2] * bm.float()[None]
            c = F.interpolate(sub_rgb[None], size=(out_size, out_size), mode="bilinear", align_corners=False)[0]
            m = F.interpolate(bm.float()[None, None], size=(out_size, out_size), mode="nearest")[0]
            crops.append(c)
            masks.append(m)
    if not crops:
        return None, None
    return torch.stack(crops, dim=0), torch.stack(masks, dim=0)


@torch.inference_mode()
def compute_selfbg_glob_sim(enc, q_rgb: dict, rgb_t: torch.Tensor, masks_t: torch.Tensor, p_k_np: np.ndarray, out_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-proposal max similarity to self-supervised 4x3 scene background cells (~42ms)."""
    K_n, H0, W0 = masks_t.shape
    fg_idx = np.where(p_k_np.max(axis=-1) >= 0.12)[0]
    if len(fg_idx) > 0:
        fg_union = masks_t[torch.from_numpy(fg_idx).cuda()].any(dim=0)
    else:
        fg_union = torch.zeros((H0, W0), dtype=torch.bool, device="cuda")
    gc, gm = make_global_bg_crops(rgb_t, ~fg_union, out_size=out_size, nx=4, ny=3, min_frac=0.35)
    if gc is None:
        z = np.zeros(K_n, dtype=np.float32)
        return z, z.copy()
    q_gbg = enc.encode_tensors(gc, gm, batch_size=64)
    gt_tan = 0.5 * (tanimoto_mat(q_rgb["cls"], q_gbg["cls"]) + tanimoto_mat(q_rgb["gem"], q_gbg["gem"]))
    gt_cos = F.normalize(q_rgb["cls"], dim=-1) @ F.normalize(q_gbg["cls"], dim=-1).T
    return (
        gt_tan.amax(dim=-1).cpu().numpy().astype(np.float32),
        gt_cos.amax(dim=-1).cpu().numpy().astype(np.float32),
    )


def apply_selfbg_penalty(
    sim_np: np.ndarray,
    bg_tan: np.ndarray | None,
    bg_cos: np.ndarray | None,
    mode: str = "none",
    lam: float = 4.0,
    margin: float = 0.10,
    w_bg: float = 1.0,
    bias: float = -0.05,
    temp: float = 0.10,
) -> np.ndarray:
    """Apply unified SelfBg-Contrast background suppression to similarity matrix [K, C]."""
    if mode == "none":
        return sim_np
    if mode == "formA":
        if bg_tan is None:
            return sim_np
        pen = np.exp(-float(lam) * np.maximum(0.0, bg_tan[:, None] - sim_np + float(margin)))
        return (sim_np * pen).astype(np.float32)
    if mode == "formB":
        if bg_cos is None:
            return sim_np
        z = np.clip((sim_np - float(w_bg) * bg_cos[:, None] - float(bias)) / max(float(temp), 1e-4), -30.0, 30.0)
        gate = 1.0 / (1.0 + np.exp(-z))
        return (sim_np * gate).astype(np.float32)
    return sim_np


def make_dargbn_pil(g_im: np.ndarray, clahe, norm_t: torch.Tensor | None, norm_val_t: torch.Tensor | None) -> Image.Image:
    """Build exact [Ch0=Gray, Ch1=CLAHE, Ch2=Nz_or_Gray] PIL RGB image (reusing GPU normals!)."""
    ch1 = clahe.apply(g_im)
    if norm_t is not None and norm_val_t is not None:
        nz_u8 = torch.clamp(((norm_t[2] - 0.5) * 2.0).clamp(0.0, 1.0) * 255.0, 0.0, 255.0).byte().cpu().numpy()
        vn_np = norm_val_t.cpu().numpy()
        ch2 = np.where(vn_np, nz_u8, g_im)
    else:
        ch2 = g_im
    return Image.fromarray(np.stack([g_im, ch1, ch2], axis=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--class_map", required=True)
    p.add_argument("--dataset", required=True, choices=["xyzibd", "itoddmv", "ipd"])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--targets", required=True)
    p.add_argument("--img_size", type=int, default=800)
    p.add_argument("--img_h", type=int, default=0)
    p.add_argument("--img_w", type=int, default=0)
    p.add_argument("--input_mode", default="gray", choices=["gray", "dargbn"])
    p.add_argument("--pre_thr", type=float, default=0.035)
    p.add_argument("--pre_dedup_iou", type=float, default=0.0)
    p.add_argument("--max_props", type=int, default=80)
    p.add_argument("--no_sam", action="store_true", default=False)
    p.add_argument("--sam_model", default="sam2.1_b.pt")
    p.add_argument("--sam_half", action="store_true", default=False)
    p.add_argument("--dino_model", default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--dino_size", type=int, default=256)
    p.add_argument("--n_subdiv", type=int, default=2)
    p.add_argument("--n_inplane", type=int, default=4)
    p.add_argument("--top_m", type=int, default=4)
    p.add_argument("--norm_weight", type=float, default=0.35)
    p.add_argument("--alpha", type=float, default=0.25)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--rel_w", type=float, default=0.20)
    p.add_argument("--rel_temp", type=float, default=0.02)
    p.add_argument("--geo_mode", default="both", choices=["both", "pca", "box", "none"])
    p.add_argument("--box_blend_w", type=float, default=0.40)
    p.add_argument("--same_nms_iou", type=float, default=0.0)
    p.add_argument("--cross_nms_iou", type=float, default=0.80)
    p.add_argument("--soft_nms_iou", type=float, default=0.0)
    p.add_argument("--soft_nms_sigma", type=float, default=0.35)
    p.add_argument("--prom_pen", type=float, default=1.0)
    p.add_argument("--top_k_cls", type=int, default=2)
    p.add_argument("--top_k_ratio", type=float, default=0.88)
    p.add_argument("--selfbg_mode", default="none", choices=["none", "formA", "formB"])
    p.add_argument("--selfbg_lam", type=float, default=4.0)
    p.add_argument("--selfbg_margin", type=float, default=0.10)
    p.add_argument("--selfbg_w", type=float, default=1.0)
    p.add_argument("--selfbg_bias", type=float, default=-0.05)
    p.add_argument("--selfbg_temp", type=float, default=0.10)
    p.add_argument("--dump_selfbg", action="store_true", default=False)
    p.add_argument("--conf_thr", type=float, default=0.001)
    p.add_argument("--max_dets", type=int, default=100)
    p.add_argument("--tag", default="cadgeoh2_v2")
    p.add_argument("--cache_dir", default="")
    p.add_argument("--out_path", required=True)
    p.add_argument("--dump_raw", default="")
    args = p.parse_args()

    bop_root = get_bop_path()
    ds_dir = bop_root / args.dataset
    dp_split = dataset_params.get_split_params(str(bop_root), args.dataset, args.split)
    default_sensor = dp_split["eval_sensor"]
    default_modality = dp_split["eval_modality"]
    targets = load_bop_targets(ds_dir / args.targets)

    cfg = YAMLConfig(args.config)
    det_model = cfg.model.cuda().eval()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ck["ema"]["module"] if ("ema" in ck and "module" in ck["ema"]) else ck.get("model", ck)
    det_model.load_state_dict(sd, strict=True)
    ih = args.img_h if args.img_h > 0 else args.img_size
    iw = args.img_w if args.img_w > 0 else args.img_size
    tf = T.Compose([
        T.Resize((ih, iw)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    print(f"[LOAD] H2-DETR-X (ema) <- {args.checkpoint} (sz={ih}x{iw}, mode={args.input_mode})", flush=True)

    cache_dir = Path(args.cache_dir) if args.cache_dir else get_cache_dir()
    enc1 = DinoEncoder(args.dino_model, img_size=args.dino_size, device="cuda")
    bank1_p = cache_dir / f"{args.dataset}_v4_{args.dino_model.replace('/', '_')}_sz{args.dino_size}_sd{args.n_subdiv}_ip{args.n_inplane}_norm.pt"
    bank1 = torch.load(bank1_p, map_location="cpu", weights_only=False)
    sc1_rgb = TanimotoMuseScorer(bank1, key_prefix="", device="cuda")
    sc1_norm = TanimotoMuseScorer(bank1, key_prefix="norm_", device="cuda")
    obj_ids = bank1["obj_ids"]
    diams_np, exts_np = sc1_rgb.diams, sc1_rgb.exts

    cm = json.loads(Path(args.class_map).read_text())
    cls_to_oid = [int(cm["cls_to_oid"][str(i)]) for i in range(len(obj_ids))]
    assert cls_to_oid == list(obj_ids), f"class_map mismatch: {cls_to_oid} vs {obj_ids}"

    sam = None
    use_sam_half = args.sam_half
    if not args.no_sam:
        from ultralytics import SAM
        sam = SAM(resolve_sam_path(args.sam_model))

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = det_model(torch.zeros(1, 3, ih, iw, device="cuda"))
    if sam is not None:
        try:
            _ = sam(np.zeros((480, 640, 3), dtype=np.uint8), bboxes=[[10, 10, 100, 100]], half=use_sam_half, verbose=False, device=0)
        except Exception:
            use_sam_half = False
            _ = sam(np.zeros((480, 640, 3), dtype=np.uint8), bboxes=[[10, 10, 100, 100]], half=False, verbose=False, device=0)
    torch.cuda.synchronize()

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)) if args.input_mode == "dargbn" else None
    cam_cache = {}
    all_results = []
    raw_dump = [] if args.dump_raw else None
    timings = []
    stage_ts = {"prep": [], "det": [], "geo": [], "sam": [], "dino": [], "post": []}

    for sid, im_id, t_sensor in tqdm(targets, desc=f"{args.tag}_{args.dataset}"):
        sensor = t_sensor or default_sensor
        scene_dir = ds_dir / args.split / f"{sid:06d}"
        im_path, dp_path, _ = resolve_image_paths(scene_dir, sensor, default_modality, im_id)
        if (sid, sensor) not in cam_cache:
            cam_cache[(sid, sensor)] = inout.load_json(str(scene_dir / f"scene_camera_{sensor}.json"), keys_to_int=True)
        cam = cam_cache[(sid, sensor)][im_id]
        K_mat = np.array(cam["cam_K"], dtype=np.float32).reshape(3, 3)
        fx, fy, cx, cy = float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])
        f_mean = 0.5 * (fx + fy)

        raw_im = cv2.imread(str(im_path), cv2.IMREAD_UNCHANGED)
        rgb = to_uint8_rgb(raw_im)
        H0, W0 = rgb.shape[:2]
        g_im = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        depth_np = cv2.imread(str(dp_path), cv2.IMREAD_UNCHANGED).astype(np.float32) * float(cam["depth_scale"]) if (dp_path and Path(dp_path).exists()) else None

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        # Compute GPU depth normals ONCE (shared across DA-RGBN input + Geo + DINO normal branch!)
        depth_t, norm_t, norm_val_t = None, None, None
        if depth_np is not None:
            depth_t = torch.from_numpy(depth_np).cuda()
            norm_t, norm_val_t = depth_to_normal_rgb_gpu(depth_t, fx, fy, cx, cy, is_real=True, onesided=True)

        if args.input_mode == "dargbn":
            det_pil = make_dargbn_pil(g_im, clahe, norm_t, norm_val_t)
        else:
            det_pil = Image.fromarray(np.repeat(g_im[..., None], 3, axis=2))
        t_prep = time.perf_counter()

        # Stage 1: H2-DETR-X
        x = tf(det_pil).unsqueeze(0).cuda()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = det_model(x)
        probs = outs["pred_logits"][0].float().sigmoid()
        boxes_cxcywh = outs["pred_boxes"][0].float()
        t_det = time.perf_counter()

        # Stage 2: GeoBox 3D Pre-Filter + Pre-SAM2 same-class soft-dedup
        max_p, _ = probs.max(dim=-1)
        keep_idx = torch.where(max_p >= args.pre_thr)[0]
        if len(keep_idx) == 0:
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - t0)
            continue

        b_k = boxes_cxcywh[keep_idx]
        x1 = ((b_k[:, 0] - 0.5 * b_k[:, 2]) * W0).clamp(0, W0)
        y1 = ((b_k[:, 1] - 0.5 * b_k[:, 3]) * H0).clamp(0, H0)
        x2 = ((b_k[:, 0] + 0.5 * b_k[:, 2]) * W0).clamp(0, W0)
        y2 = ((b_k[:, 1] + 0.5 * b_k[:, 3]) * H0).clamp(0, H0)
        boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
        p_k_np = probs[keep_idx].cpu().numpy()

        if depth_t is not None:
            depth_ds = F.interpolate(depth_t[None, None], size=(max(H0 // 4, 16), max(W0 // 4, 16)), mode="nearest")[0, 0]
            geo_box, z_fg_arr = compute_geobox_matrix(boxes_xyxy, depth_ds, fx, fy, 4, diams_np)
        else:
            geo_box = np.ones_like(p_k_np)
            z_fg_arr = np.full((len(p_k_np),), -1.0, dtype=np.float32)

        pre_sc = (p_k_np * geo_box).max(axis=-1)
        top_c_pre = (p_k_np * geo_box).argmax(axis=-1)
        det_boxes_np = boxes_xyxy.cpu().numpy()
        if args.pre_dedup_iou > 0.0:
            dd = pre_sam_dedup(det_boxes_np, pre_sc, top_c_pre, args.pre_dedup_iou)
            boxes_xyxy = boxes_xyxy[torch.from_numpy(dd).cuda()]
            det_boxes_np = det_boxes_np[dd]
            p_k_np = p_k_np[dd]
            geo_box = geo_box[dd]
            z_fg_arr = z_fg_arr[dd]
            pre_sc = pre_sc[dd]

        if len(p_k_np) > args.max_props:
            sel = np.argsort(-pre_sc)[:args.max_props]
            boxes_xyxy = boxes_xyxy[torch.from_numpy(sel).cuda()]
            det_boxes_np = det_boxes_np[sel]
            p_k_np = p_k_np[sel]
            geo_box = geo_box[sel]
            z_fg_arr = z_fg_arr[sel]

        K_n = len(p_k_np)
        t_geo = time.perf_counter()

        # Stage 3: SAM2.1 mask refinement + 3D PCA + 3D prominence
        if sam is not None:
            masks_chunks = []
            for s in range(0, K_n, 64):
                e = min(s + 64, K_n)
                sr = sam(rgb, bboxes=det_boxes_np[s:e].tolist(), half=use_sam_half, verbose=False, device=0)[0]
                mc = sr.masks.data.to("cuda") > 0.5
                if mc.shape[1:] != (H0, W0):
                    mc = F.interpolate(mc.float().unsqueeze(1), size=(H0, W0), mode="nearest").squeeze(1) > 0.5
                masks_chunks.append(mc)
            masks_t = torch.cat(masks_chunks, dim=0)
            if masks_t.shape[0] < K_n:
                K_n = masks_t.shape[0]
                boxes_xyxy = boxes_xyxy[:K_n]; det_boxes_np = det_boxes_np[:K_n]
                p_k_np = p_k_np[:K_n]; geo_box = geo_box[:K_n]; z_fg_arr = z_fg_arr[:K_n]
            masks_t = masks_t[:K_n]
            mask_boxes_np = mask_tight_boxes_gpu(masks_t).cpu().numpy()
        else:
            masks_t = torch.zeros((K_n, H0, W0), dtype=torch.bool, device="cuda")
            b_int = det_boxes_np.astype(np.int64)
            for i in range(K_n):
                bx1, by1, bx2, by2 = b_int[i]
                if bx2 > bx1 + 2 and by2 > by1 + 2:
                    masks_t[i, by1:by2, bx1:bx2] = True
            mask_boxes_np = det_boxes_np.copy()

        geo_pca = np.ones_like(p_k_np)
        valid_n_frac = np.zeros(K_n, dtype=np.float32)
        prom_dz = np.zeros(K_n, dtype=np.float32)
        prom_nstd = np.ones(K_n, dtype=np.float32)
        prom_flag = np.zeros(K_n, dtype=bool)
        if depth_t is not None:
            est_L, est_W, _, _ = gpu_mask_geom_stats(masks_t, depth_t, f_mean, ds=4)
            geo_pca = geom3d_weights(est_L, est_W, diams_np, exts_np)
            Hs_ds, Ws_ds = max(H0 // 4, 16), max(W0 // 4, 16)
            m_ds = F.interpolate(masks_t.float().unsqueeze(1), size=(Hs_ds, Ws_ds), mode="nearest").squeeze(1)
            nv_ds = F.interpolate(norm_val_t.float()[None, None], size=(Hs_ds, Ws_ds), mode="nearest")[0, 0]
            valid_n_frac = ((m_ds * nv_ds).sum(dim=(1, 2)) / m_ds.sum(dim=(1, 2)).clamp_min(1.0)).cpu().numpy()
            prom_dz, prom_nstd, prom_flag = compute_3d_prominence_gpu(masks_t, depth_t, norm_t, norm_val_t, ds=4)
        t_sam = time.perf_counter()

        # Stage 4: Top-M Fast DINOv3-L RGB + Normal verification
        rgb_t = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255.0
        crops1_rgb, cm1_rgb = gpu_square_crops(rgb_t, masks_t, boxes_xyxy, out_size=args.dino_size, bg_val=0.0)
        q1_rgb = enc1.encode_tensors(crops1_rgb, cm1_rgb, batch_size=64)
        sim_t = fast_topm_score(sc1_rgb, q1_rgb, top_m=args.top_m)

        has_n = np.where(valid_n_frac >= 0.12)[0]
        if norm_t is not None and len(has_n) > 0:
            hi = torch.from_numpy(has_n).cuda()
            crops1_n, cm1_n = gpu_square_crops(norm_t, masks_t[hi], boxes_xyxy[hi], out_size=args.dino_size, bg_val=0.0)
            q1_n = enc1.encode_tensors(crops1_n, cm1_n, batch_size=64)
            sim1_n = torch.zeros_like(sim_t)
            sim1_n[hi] = fast_topm_score(sc1_norm, q1_n, top_m=args.top_m)
            w_n = torch.from_numpy((args.norm_weight * np.clip(valid_n_frac / 0.35, 0.0, 1.0))[:, None]).cuda()
            sim_t = (1.0 - w_n) * sim_t + w_n * sim1_n
        sim_comb_np = sim_t.cpu().numpy().astype(np.float32)
        bg_tan_np = bg_cos_np = None
        if args.selfbg_mode != "none" or args.dump_selfbg:
            bg_tan_np, bg_cos_np = compute_selfbg_glob_sim(enc1, q1_rgb, rgb_t, masks_t, p_k_np, out_size=args.dino_size)
        sim_used_np = apply_selfbg_penalty(
            sim_comb_np, bg_tan_np, bg_cos_np,
            mode=args.selfbg_mode, lam=args.selfbg_lam, margin=args.selfbg_margin,
            w_bg=args.selfbg_w, bias=args.selfbg_bias, temp=args.selfbg_temp,
        )
        t_dino = time.perf_counter()

        # Stage 5: Final scoring + mask-box blend + Soft-NMS + prominence penalty
        mask_iou_mat = compute_mask_iou_matrix_gpu(masks_t, ds=4) if (args.same_nms_iou > 0.0 or args.dump_raw) else None
        im_dets = build_final_dets_for_image(
            sid, im_id, det_boxes_np, mask_boxes_np, p_k_np, sim_used_np, geo_pca, geo_box,
            obj_ids, args.alpha, args.beta, args.gamma, args.rel_w, args.rel_temp,
            args.box_blend_w, args.same_nms_iou, args.cross_nms_iou,
            args.top_k_cls, args.top_k_ratio, args.conf_thr, args.max_dets,
            mask_iou_mat=mask_iou_mat, geo_mode=args.geo_mode,
            soft_nms_iou=args.soft_nms_iou, soft_nms_sigma=args.soft_nms_sigma,
            prom_flag=prom_flag, prom_pen=args.prom_pen,
        )

        torch.cuda.synchronize()
        t_end = time.perf_counter()
        dt = t_end - t0
        timings.append(dt)
        stage_ts["prep"].append(t_prep - t0)
        stage_ts["det"].append(t_det - t_prep)
        stage_ts["geo"].append(t_geo - t_det)
        stage_ts["sam"].append(t_sam - t_geo)
        stage_ts["dino"].append(t_dino - t_sam)
        stage_ts["post"].append(t_end - t_dino)

        for d in im_dets:
            d["time"] = float(dt)
            all_results.append(d)

        if raw_dump is not None:
            raw_dump.append({
                "scene_id": int(sid), "image_id": int(im_id),
                "det_boxes": det_boxes_np.astype(np.float32),
                "mask_boxes": mask_boxes_np.astype(np.float32),
                "p_k": p_k_np.astype(np.float32),
                "sim_comb": sim_comb_np.astype(np.float32),
                "geo_pca": geo_pca.astype(np.float32),
                "geo_box": geo_box.astype(np.float32),
                "z_fg": z_fg_arr.astype(np.float32),
                "prom_dz": prom_dz.astype(np.float32),
                "prom_nstd": prom_nstd.astype(np.float32),
                "prom_flag": prom_flag.astype(bool),
                "mask_iou": mask_iou_mat.astype(np.float16) if mask_iou_mat is not None else None,
                "bg_glob_tan": bg_tan_np.astype(np.float32) if bg_tan_np is not None else None,
                "bg_glob_cos": bg_cos_np.astype(np.float32) if bg_cos_np is not None else None,
                "time": float(dt),
            })

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inout.save_json(str(out_path), all_results)
    if raw_dump is not None:
        dp_out = Path(args.dump_raw)
        dp_out.parent.mkdir(parents=True, exist_ok=True)
        with open(dp_out, "wb") as fh:
            pickle.dump({"obj_ids": obj_ids, "records": raw_dump}, fh)
        print(f"[DUMP] Saved raw val dump -> {dp_out}", flush=True)

    st_str = " | ".join(f"{k}={np.mean(v)*1000:.1f}ms" for k, v in stage_ts.items() if v)
    print(f"[DONE] {len(all_results)} dets / {len(timings)} imgs -> {out_path}", flush=True)
    print(f"[TIME] mean={np.mean(timings):.3f}s/img | med={np.median(timings):.3f}s | p95={np.percentile(timings, 95):.3f}s | {st_str}", flush=True)


if __name__ == "__main__":
    main()
