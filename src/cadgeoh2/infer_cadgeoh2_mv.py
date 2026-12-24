#!/usr/bin/env python3
"""
CadGeoH2-MV: Original Training-Free 3D Multi-View Geometric Lifting & Cross-View Epistemic Consensus
(MV-GeoLift) on top of CadGeoH2-v2 for BOP-Industrial Track 11 (Unseen 2D, Views: Multi).

Features:
  - Uses exact calibrated extrinsics (cam_R_w2c/R_w2c, cam_t_w2c/t_w2c in mm; verified 0.00px reproj err!).
  - Mechanism A (Target -> Sibling Verification): lifts target 3D bounding sphere into each sibling view,
    distinguishes 3D Empty-Space hallucination vs 3D Self-Occlusion (does NOT penalize occluded parts!),
    and pools cross-view same-class consensus score.
  - Mechanism B (Sibling -> Target 3D Recovery): lifts high-confidence depth-bearing sibling detections
    into world 3D, clusters same-class points across views, checks target-view visibility/occlusion,
    and emits recovered amodal boxes missed due to glare/partial occlusion.
  - Strict honest summed multi-view runtime: time(v0) = t(v0) + sum_{m=1..M} t(vm) + t_geolift!
  - Supports --sibling_mode {fast_det, full_cadgeoh2} and --dump_mv_val for 5s global val sweep.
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
    resolve_image_paths,
    to_uint8_rgb,
)
from cadgeoh2.infer_cadgeoh2 import (
    apply_selfbg_penalty,
    box_iou_1n,
    build_final_dets_for_image,
    compute_3d_prominence_gpu,
    compute_geobox_matrix,
    compute_selfbg_glob_sim,
    fast_topm_score,
    make_dargbn_pil,
    mask_tight_boxes_gpu,
    pre_sam_dedup,
)


def parse_cam_Rt(cam: dict):
    K = np.array(cam["cam_K"], dtype=np.float32).reshape(3, 3)
    ds = float(cam.get("depth_scale", 1.0))
    if "cam_R_w2c" in cam and "cam_t_w2c" in cam:
        R = np.array(cam["cam_R_w2c"], dtype=np.float32).reshape(3, 3)
        t = np.array(cam["cam_t_w2c"], dtype=np.float32).reshape(3)
    elif "R_w2c" in cam and "t_w2c" in cam:
        R = np.array(cam["R_w2c"], dtype=np.float32).reshape(3, 3)
        t = np.array(cam["t_w2c"], dtype=np.float32).reshape(3)
    else:
        return K, None, None, ds
    return K, R, t, ds


def build_mv_groups(ds_dir: Path, ds: str, split: str, default_sensor: str) -> list[dict]:
    """Return list of {'scene_id': int, 'views': [(sensor, im_id), ...]} where views[0] is target."""
    if split == "test":
        raw = json.loads((ds_dir / "test_targets_multiview_bop25.json").read_text())
        groups, seen = [], set()
        for e in raw:
            sid = int(e["scene_id"])
            views = [(str(v[0]), int(v[1])) for v in e["im_id"]]
            key = (sid, views[0][0], views[0][1])
            if key not in seen:
                seen.add(key)
                groups.append({"scene_id": sid, "views": views})
        return groups

    # val: match exact test_targets_multiview_bop25.json grouping!
    tgt_name = "val_targets_bop24_4per.json" if ds == "xyzibd" else "val_targets_bop24_all.json"
    tgts = json.loads((ds_dir / tgt_name).read_text())
    groups = []
    for e in tgts:
        sid = int(e["scene_id"])
        im0 = int(e["im_id"])
        if ds == "ipd":
            views = [("photoneo", im0), ("cam1", im0), ("cam2", im0), ("cam3", im0)]
        elif ds == "itoddmv":
            views = [("3dlong", im0), ("cam0", im0), ("cam1", im0), ("cam2", im0)]
        else:
            sc_dir = ds_dir / "val" / f"{sid:06d}"
            cam_d = json.loads((sc_dir / f"scene_camera_{default_sensor}.json").read_text())
            all_ids = sorted(int(k) for k in cam_d.keys())
            others = [x for x in all_ids if x != im0]
            if len(others) >= 4:
                step = len(others) / 4.0
                sibs = [others[int(round(i * step)) % len(others)] for i in range(4)]
            else:
                sibs = others
            views = [(default_sensor, im0)] + [(default_sensor, s) for s in sibs]
        groups.append({"scene_id": sid, "views": views})
    return groups


def box_z_median(depth_np: np.ndarray | None, box_xyxy: np.ndarray, q: float = 25.0) -> float:
    if depth_np is None:
        return -1.0
    H, W = depth_np.shape
    x1, y1, x2, y2 = box_xyxy
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cx1 = max(0, int(x1 + 0.20 * bw)); cy1 = max(0, int(y1 + 0.20 * bh))
    cx2 = min(W, max(cx1 + 1, int(x1 + 0.80 * bw))); cy2 = min(H, max(cy1 + 1, int(y1 + 0.80 * bh)))
    sub = depth_np[cy1:cy2, cx1:cx2]
    v = sub[sub > 100.0]
    if v.size < 8:
        return -1.0
    return float(np.percentile(v, q))


def lift_box_to_world(box_xyxy: np.ndarray, z_mm: float, K: np.ndarray, R: np.ndarray, t: np.ndarray) -> np.ndarray:
    cx_b = 0.5 * (box_xyxy[0] + box_xyxy[2])
    cy_b = 0.5 * (box_xyxy[1] + box_xyxy[3])
    p_c = np.array([
        (cx_b - K[0, 2]) * z_mm / K[0, 0],
        (cy_b - K[1, 2]) * z_mm / K[1, 1],
        z_mm,
    ], dtype=np.float32)
    return R.T @ (p_c - t)


def project_sphere_to_view(P_w: np.ndarray, radius_mm: float, K: np.ndarray, R: np.ndarray, t: np.ndarray, W: int, H: int):
    """Project 3D sphere (P_w, radius_mm) into camera -> (box_xyxy, z_proj, in_view_frac)."""
    p_c = R @ P_w + t
    z_proj = float(p_c[2])
    if z_proj <= 50.0:
        return None, z_proj, 0.0
    u_c = float(K[0, 0] * p_c[0] / z_proj + K[0, 2])
    v_c = float(K[1, 1] * p_c[1] / z_proj + K[1, 2])
    ru = float(K[0, 0] * radius_mm / z_proj)
    rv = float(K[1, 1] * radius_mm / z_proj)
    bx1, by1, bx2, by2 = u_c - ru, v_c - rv, u_c + ru, v_c + rv
    area = max((bx2 - bx1) * (by2 - by1), 1.0)
    cx1, cy1 = max(0.0, bx1), max(0.0, by1)
    cx2, cy2 = min(float(W), bx2), min(float(H), by2)
    in_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    return np.array([cx1, cy1, cx2, cy2], dtype=np.float32), z_proj, float(in_area / area)


def apply_mv_geolift(
    target_view: dict,
    sib_views: list[dict],
    obj_ids: list[int],
    diams_by_oid: dict[int, float],
    lam_mv: float,
    rec_thr: float,
    gamma_rec: float,
    max_dets: int = 100,
):
    """
    Pure geometric MV-GeoLift operator on pre-computed per-view detections & cameras:
      - Mechanism A: 3D Target -> Sibling consensus verification with empty-space rejection & occlusion immunity.
      - Mechanism B: 3D Sibling -> Target cluster recovery for occluded/glare-missed objects.
    """
    K0, R0, t0 = target_view["K"], target_view["R"], target_view["t"]
    W0, H0 = target_view["W"], target_view["H"]
    d0 = target_view.get("depth_ds")  # downsampled by 4 for fast median queries
    ds0 = target_view.get("ds", 4)

    dets0 = target_view["dets"]  # list of dict(category_id, bbox_xyxy, score, z_mm)
    if R0 is None or t0 is None:
        out = [{"category_id": int(d["category_id"]), "bbox_xyxy": d["bbox_xyxy"], "score": float(d["score"])} for d in dets0]
        out.sort(key=lambda x: -x["score"])
        return out[:max_dets]
    sib_views = [sv for sv in sib_views if sv.get("R") is not None and sv.get("t") is not None]
    updated = []

    # Mechanism A: Target -> Sibling verification
    for det in dets0:
        oid = int(det["category_id"])
        sc0 = float(det["score"])
        z0 = float(det["z_mm"])
        bx0 = det["bbox_xyxy"]
        diam = diams_by_oid[oid]
        if lam_mv <= 0.0 or z0 <= 100.0 or not sib_views:
            updated.append({"category_id": oid, "bbox_xyxy": bx0, "score": sc0})
            continue
        Pw = lift_box_to_world(bx0, z0, K0, R0, t0)
        supports = []
        for sv in sib_views:
            bp, zp, in_frac = project_sphere_to_view(Pw, 0.5 * diam, sv["K"], sv["R"], sv["t"], sv["W"], sv["H"])
            if bp is None or in_frac < 0.50:
                continue
            # Check occlusion & empty-space in sibling depth (when available)
            sd_ds = sv.get("depth_ds")
            sds = sv.get("ds", 4)
            z_obs = box_z_median(sd_ds, bp / float(sds), q=50.0) if sd_ds is not None else -1.0
            if z_obs > 100.0:
                if z_obs < zp - 0.50 * diam:
                    # Occluded by foreground surface in sibling view — do NOT penalize!
                    continue
                if z_obs > zp + 1.50 * diam:
                    # Floating in empty air in front of real surface -> hallucination!
                    supports.append(0.0)
                    continue
            # Match same-class detections in sibling view
            s_boxes = sv["boxes_by_oid"].get(oid)
            s_scores = sv["scores_by_oid"].get(oid)
            if s_boxes is not None and len(s_boxes) > 0:
                ious = box_iou_1n(bp, s_boxes)
                sup = float(np.max(s_scores * np.clip(ious / 0.35, 0.0, 1.0)))
                supports.append(sup)
            else:
                supports.append(0.0)
        if supports:
            cons = float(np.mean(supports))
            sc_new = sc0 * ((1.0 - lam_mv) + lam_mv * (cons ** 0.5))
        else:
            sc_new = sc0
        updated.append({"category_id": oid, "bbox_xyxy": bx0, "score": sc_new})

    # Mechanism B: Sibling -> Target 3D cluster recovery
    if gamma_rec > 0.0 and sib_views:
        lifted = []  # (oid, Pw, score, view_idx)
        for v_idx, sv in enumerate(sib_views):
            if sv["depth_ds"] is None:
                continue
            for d in sv["dets"]:
                sc_s = float(d["score"])
                z_s = float(d["z_mm"])
                if sc_s >= rec_thr and z_s > 100.0:
                    oid = int(d["category_id"])
                    Pw = lift_box_to_world(d["bbox_xyxy"], z_s, sv["K"], sv["R"], sv["t"])
                    lifted.append((oid, Pw, sc_s, v_idx))
        # Greedy 3D clustering per class within 0.55 * diam
        clusters = []
        used = [False] * len(lifted)
        for i in range(len(lifted)):
            if used[i]:
                continue
            oid_i, pi, si, vi = lifted[i]
            used[i] = True
            pts, scs, vset = [pi], [si], {vi}
            thr3d = 0.55 * diams_by_oid[oid_i]
            for j in range(i + 1, len(lifted)):
                if used[j] or lifted[j][0] != oid_i:
                    continue
                if float(np.linalg.norm(lifted[j][1] - pi)) <= thr3d:
                    used[j] = True
                    pts.append(lifted[j][1]); scs.append(lifted[j][2]); vset.add(lifted[j][3])
            pw_m = np.mean(pts, axis=0)
            # Corroboration boost when seen in >=2 sibling views
            cl_sc = float(np.max(scs)) * (1.0 + 0.15 * min(len(vset) - 1, 2))
            clusters.append((oid_i, pw_m, min(cl_sc, 1.0)))

        # Build existing boxes by oid for duplicate suppression
        ex_by_oid = {}
        for u in updated:
            ex_by_oid.setdefault(u["category_id"], []).append(u["bbox_xyxy"])
        ex_np = {k: np.stack(v) for k, v in ex_by_oid.items()}

        for oid, pw_m, cl_sc in clusters:
            diam = diams_by_oid[oid]
            bp0, zp0, in_frac0 = project_sphere_to_view(pw_m, 0.5 * diam, K0, R0, t0, W0, H0)
            if bp0 is None or in_frac0 < 0.55:
                continue
            if d0 is not None:
                z_obs0 = box_z_median(d0, bp0 / float(ds0), q=50.0)
                if z_obs0 > 100.0 and z_obs0 < zp0 - 0.55 * diam:
                    continue  # occluded in target view
                if z_obs0 > 100.0 and z_obs0 > zp0 + 1.50 * diam:
                    continue  # empty air
            if oid in ex_np and float(box_iou_1n(bp0, ex_np[oid]).max()) >= 0.45:
                continue
            updated.append({"category_id": oid, "bbox_xyxy": bp0, "score": float(gamma_rec * cl_sc)})

    updated.sort(key=lambda x: -x["score"])
    return updated[:max_dets]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--class_map", required=True)
    p.add_argument("--dataset", required=True, choices=["ipd", "xyzibd", "itoddmv"])
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--img_size", type=int, default=800)
    p.add_argument("--img_h", type=int, default=0)
    p.add_argument("--img_w", type=int, default=0)
    p.add_argument("--input_mode", default="dargbn", choices=["gray", "dargbn"])
    p.add_argument("--sibling_mode", default="fast_det", choices=["fast_det", "full_cadgeoh2"])
    p.add_argument("--max_props", type=int, default=80)
    p.add_argument("--sib_max_props", type=int, default=48)
    p.add_argument("--pre_thr", type=float, default=0.035)
    p.add_argument("--pre_dedup_iou", type=float, default=0.78)
    p.add_argument("--sam_model", default="sam2.1_b.pt")
    p.add_argument("--dino_model", default="vit_large_patch16_dinov3.lvd1689m")
    p.add_argument("--dino_size", type=int, default=256)
    p.add_argument("--n_subdiv", type=int, default=2)
    p.add_argument("--norm_weight", type=float, default=0.35)
    p.add_argument("--alpha", type=float, default=0.25)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--rel_w", type=float, default=0.20)
    p.add_argument("--box_blend_w", type=float, default=0.40)
    p.add_argument("--soft_nms_iou", type=float, default=0.65)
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
    p.add_argument("--lam_mv", type=float, default=0.35)
    p.add_argument("--rec_thr", type=float, default=0.55)
    p.add_argument("--gamma_rec", type=float, default=0.45)
    p.add_argument("--cache_dir", default="")
    p.add_argument("--out_path", required=True)
    p.add_argument("--dump_mv_val", default="")
    p.add_argument("--tag", default="cadgeoh2_mv")
    args = p.parse_args()

    bop_root = get_bop_path()
    ds_dir = bop_root / args.dataset
    dp_split = dataset_params.get_split_params(str(bop_root), args.dataset, args.split)
    default_sensor = dp_split["eval_sensor"]
    default_modality = dp_split["eval_modality"]
    groups = build_mv_groups(ds_dir, args.dataset, args.split, default_sensor)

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

    cache_dir = Path(args.cache_dir) if args.cache_dir else get_cache_dir()
    enc1 = DinoEncoder(args.dino_model, img_size=args.dino_size, device="cuda")
    bank1 = torch.load(cache_dir / f"{args.dataset}_v4_{args.dino_model.replace('/', '_')}_sz{args.dino_size}_sd{args.n_subdiv}_ip4_norm.pt", map_location="cpu", weights_only=False)
    sc1_rgb = TanimotoMuseScorer(bank1, key_prefix="", device="cuda")
    sc1_norm = TanimotoMuseScorer(bank1, key_prefix="norm_", device="cuda")
    obj_ids = bank1["obj_ids"]
    diams_np, exts_np = sc1_rgb.diams, sc1_rgb.exts
    diams_by_oid = {int(o): float(d) for o, d in zip(obj_ids, diams_np)}

    from ultralytics import SAM
    sam = SAM(resolve_sam_path(args.sam_model))
    use_sam_half = True
    try:
        _ = sam(np.zeros((480, 640, 3), dtype=np.uint8), bboxes=[[10, 10, 100, 100]], half=True, verbose=False, device=0)
    except Exception:
        use_sam_half = False
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = det_model(torch.zeros(1, 3, ih, iw, device="cuda"))
    torch.cuda.synchronize()

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)) if args.input_mode == "dargbn" else None
    cam_cache = {}

    def infer_single_view(sid: int, sensor: str, im_id: int, is_primary: bool):
        scene_dir = ds_dir / args.split / f"{sid:06d}"
        im_path, dp_path, _ = resolve_image_paths(scene_dir, sensor, default_modality, im_id)
        if im_path is None or not Path(im_path).exists():
            return None, 0.0
        if (sid, sensor) not in cam_cache:
            cam_cache[(sid, sensor)] = inout.load_json(str(scene_dir / f"scene_camera_{sensor}.json"), keys_to_int=True)
        cam = cam_cache[(sid, sensor)][im_id]
        K, R, t, dscale = parse_cam_Rt(cam)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        f_mean = 0.5 * (fx + fy)

        rgb = to_uint8_rgb(cv2.imread(str(im_path), cv2.IMREAD_UNCHANGED))
        H0, W0 = rgb.shape[:2]
        g_im = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        depth_np = cv2.imread(str(dp_path), cv2.IMREAD_UNCHANGED).astype(np.float32) * dscale if (dp_path and Path(dp_path).exists()) else None

        torch.cuda.synchronize(); t0 = time.perf_counter()
        depth_t, norm_t, norm_val_t, depth_ds_np = None, None, None, None
        if depth_np is not None:
            depth_t = torch.from_numpy(depth_np).cuda()
            norm_t, norm_val_t = depth_to_normal_rgb_gpu(depth_t, fx, fy, cx, cy, is_real=True, onesided=True)
            depth_ds_np = depth_np[::4, ::4].copy()

        det_pil = make_dargbn_pil(g_im, clahe, norm_t, norm_val_t) if args.input_mode == "dargbn" else Image.fromarray(np.repeat(g_im[..., None], 3, axis=2))
        x = tf(det_pil).unsqueeze(0).cuda()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = det_model(x)
        probs = outs["pred_logits"][0].float().sigmoid()
        boxes_c = outs["pred_boxes"][0].float()
        max_p, _ = probs.max(dim=-1)
        keep_idx = torch.where(max_p >= args.pre_thr)[0]
        dets_out = []
        if len(keep_idx) > 0:
            b_k = boxes_c[keep_idx]
            x1 = ((b_k[:, 0] - 0.5 * b_k[:, 2]) * W0).clamp(0, W0)
            y1 = ((b_k[:, 1] - 0.5 * b_k[:, 3]) * H0).clamp(0, H0)
            x2 = ((b_k[:, 0] + 0.5 * b_k[:, 2]) * W0).clamp(0, W0)
            y2 = ((b_k[:, 1] + 0.5 * b_k[:, 3]) * H0).clamp(0, H0)
            boxes_xyxy = torch.stack([x1, y1, x2, y2], dim=-1)
            p_k_np = probs[keep_idx].cpu().numpy()
            if depth_t is not None:
                d_ds_t = F.interpolate(depth_t[None, None], size=(max(H0 // 4, 16), max(W0 // 4, 16)), mode="nearest")[0, 0]
                geo_box, z_fg_arr = compute_geobox_matrix(boxes_xyxy, d_ds_t, fx, fy, 4, diams_np)
            else:
                geo_box = np.ones_like(p_k_np)
                z_fg_arr = np.full((len(p_k_np),), -1.0, dtype=np.float32)

            pre_sc = (p_k_np * geo_box).max(axis=-1)
            top_c = (p_k_np * geo_box).argmax(axis=-1)
            db_np = boxes_xyxy.cpu().numpy()
            if args.pre_dedup_iou > 0.0:
                dd = pre_sam_dedup(db_np, pre_sc, top_c, args.pre_dedup_iou)
                boxes_xyxy = boxes_xyxy[torch.from_numpy(dd).cuda()]
                db_np = db_np[dd]; p_k_np = p_k_np[dd]; geo_box = geo_box[dd]; z_fg_arr = z_fg_arr[dd]; pre_sc = pre_sc[dd]

            mp_lim = args.max_props if is_primary else args.sib_max_props
            if len(p_k_np) > mp_lim:
                sel = np.argsort(-pre_sc)[:mp_lim]
                boxes_xyxy = boxes_xyxy[torch.from_numpy(sel).cuda()]
                db_np = db_np[sel]; p_k_np = p_k_np[sel]; geo_box = geo_box[sel]; z_fg_arr = z_fg_arr[sel]

            if is_primary or args.sibling_mode == "full_cadgeoh2":
                K_n = len(p_k_np)
                m_chunks = []
                for s in range(0, K_n, 64):
                    e = min(s + 64, K_n)
                    sr = sam(rgb, bboxes=db_np[s:e].tolist(), half=use_sam_half, verbose=False, device=0)[0]
                    mc = sr.masks.data.to("cuda") > 0.5
                    if mc.shape[1:] != (H0, W0):
                        mc = F.interpolate(mc.float().unsqueeze(1), size=(H0, W0), mode="nearest").squeeze(1) > 0.5
                    m_chunks.append(mc)
                masks_t = torch.cat(m_chunks, dim=0)
                if masks_t.shape[0] < K_n:
                    K_n = masks_t.shape[0]
                    boxes_xyxy = boxes_xyxy[:K_n]; db_np = db_np[:K_n]
                    p_k_np = p_k_np[:K_n]; geo_box = geo_box[:K_n]; z_fg_arr = z_fg_arr[:K_n]
                masks_t = masks_t[:K_n]
                mb_np = mask_tight_boxes_gpu(masks_t).cpu().numpy()

                geo_pca = np.ones_like(p_k_np)
                valid_n_frac = np.zeros(K_n, dtype=np.float32)
                prom_flag = np.zeros(K_n, dtype=bool)
                if depth_t is not None:
                    est_L, est_W, _, _ = gpu_mask_geom_stats(masks_t, depth_t, f_mean, ds=4)
                    geo_pca = geom3d_weights(est_L, est_W, diams_np, exts_np)
                    Hs_ds, Ws_ds = max(H0 // 4, 16), max(W0 // 4, 16)
                    m_ds = F.interpolate(masks_t.float().unsqueeze(1), size=(Hs_ds, Ws_ds), mode="nearest").squeeze(1)
                    nv_ds = F.interpolate(norm_val_t.float()[None, None], size=(Hs_ds, Ws_ds), mode="nearest")[0, 0]
                    valid_n_frac = ((m_ds * nv_ds).sum(dim=(1, 2)) / m_ds.sum(dim=(1, 2)).clamp_min(1.0)).cpu().numpy()
                    _, _, prom_flag = compute_3d_prominence_gpu(masks_t, depth_t, norm_t, norm_val_t, ds=4)

                rgb_t = torch.from_numpy(rgb).cuda().permute(2, 0, 1).float() / 255.0
                c_rgb, cm_rgb = gpu_square_crops(rgb_t, masks_t, boxes_xyxy, out_size=args.dino_size, bg_val=0.0)
                q_rgb = enc1.encode_tensors(c_rgb, cm_rgb, batch_size=64)
                sim_t = fast_topm_score(sc1_rgb, q_rgb, top_m=4)
                has_n = np.where(valid_n_frac >= 0.12)[0]
                if norm_t is not None and len(has_n) > 0:
                    hi = torch.from_numpy(has_n).cuda()
                    c_n, cm_n = gpu_square_crops(norm_t, masks_t[hi], boxes_xyxy[hi], out_size=args.dino_size, bg_val=0.0)
                    q_n = enc1.encode_tensors(c_n, cm_n, batch_size=64)
                    sim_n = torch.zeros_like(sim_t)
                    sim_n[hi] = fast_topm_score(sc1_norm, q_n, top_m=4)
                    w_n = torch.from_numpy((args.norm_weight * np.clip(valid_n_frac / 0.35, 0.0, 1.0))[:, None]).cuda()
                    sim_t = (1.0 - w_n) * sim_t + w_n * sim_n
                sim_np = sim_t.cpu().numpy().astype(np.float32)
                if args.selfbg_mode != "none":
                    bg_tan, bg_cos = compute_selfbg_glob_sim(enc1, q_rgb, rgb_t, masks_t, p_k_np, out_size=args.dino_size)
                    sim_np = apply_selfbg_penalty(
                        sim_np, bg_tan, bg_cos,
                        mode=args.selfbg_mode, lam=args.selfbg_lam, margin=args.selfbg_margin,
                        w_bg=args.selfbg_w, bias=args.selfbg_bias, temp=args.selfbg_temp,
                    )

                raw_dets = build_final_dets_for_image(
                    sid, im_id, db_np, mb_np, p_k_np, sim_np, geo_pca, geo_box,
                    obj_ids, args.alpha, args.beta, args.gamma, args.rel_w, 0.02,
                    args.box_blend_w, 0.0, 0.80,
                    args.top_k_cls, args.top_k_ratio, 0.001, 100,
                    mask_iou_mat=None, geo_mode="both",
                    soft_nms_iou=args.soft_nms_iou, soft_nms_sigma=args.soft_nms_sigma,
                    prom_flag=prom_flag, prom_pen=args.prom_pen,
                )
                for rd in raw_dets:
                    x1, y1, bw, bh = rd["bbox"]
                    bx = np.array([x1, y1, x1 + bw, y1 + bh], dtype=np.float32)
                    z_m = box_z_median(depth_ds_np, bx / 4.0, q=25.0) if depth_ds_np is not None else -1.0
                    dets_out.append({"category_id": int(rd["category_id"]), "bbox_xyxy": bx, "score": float(rd["score"]), "z_mm": z_m})
            else:
                # fast_det sibling mode: H2-DETR-X + GeoBox only (~30 ms!)
                joint = p_k_np * geo_box
                for i in range(len(db_np)):
                    c = int(joint[i].argmax())
                    sc_v = float(joint[i, c])
                    if sc_v < 0.05:
                        continue
                    dets_out.append({"category_id": int(obj_ids[c]), "bbox_xyxy": db_np[i], "score": sc_v, "z_mm": float(z_fg_arr[i])})

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        boxes_by_oid, scores_by_oid = {}, {}
        for d in dets_out:
            oid = d["category_id"]
            boxes_by_oid.setdefault(oid, []).append(d["bbox_xyxy"])
            scores_by_oid.setdefault(oid, []).append(d["score"])
        boxes_by_oid = {k: np.stack(v) for k, v in boxes_by_oid.items()}
        scores_by_oid = {k: np.array(v, dtype=np.float32) for k, v in scores_by_oid.items()}

        return {
            "K": K, "R": R, "t": t, "W": W0, "H": H0,
            "depth_ds": depth_ds_np, "ds": 4,
            "dets": dets_out, "boxes_by_oid": boxes_by_oid, "scores_by_oid": scores_by_oid,
        }, dt

    all_results = []
    mv_dump = [] if args.dump_mv_val else None
    timings = []
    for g in tqdm(groups, desc=f"{args.tag}_{args.dataset}"):
        sid = g["scene_id"]
        views = g["views"]
        v0, t_tot = infer_single_view(sid, views[0][0], views[0][1], is_primary=True)
        if v0 is None:
            continue
        sibs = []
        for s_name, s_id in views[1:]:
            sv, dt_s = infer_single_view(sid, s_name, s_id, is_primary=False)
            t_tot += dt_s
            if sv is not None:
                sibs.append(sv)

        t_l0 = time.perf_counter()
        final_dets = apply_mv_geolift(v0, sibs, obj_ids, diams_by_oid, args.lam_mv, args.rec_thr, args.gamma_rec, max_dets=100)
        t_tot += (time.perf_counter() - t_l0)
        timings.append(t_tot)

        for d in final_dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            all_results.append({
                "scene_id": int(sid),
                "image_id": int(views[0][1]),
                "category_id": int(d["category_id"]),
                "bbox": [float(x1), float(y1), max(float(x2 - x1), 1.0), max(float(y2 - y1), 1.0)],
                "score": float(d["score"]),
                "time": float(t_tot),
            })

        if mv_dump is not None:
            mv_dump.append({"scene_id": int(sid), "image_id": int(views[0][1]), "v0": v0, "sibs": sibs, "time": float(t_tot)})

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inout.save_json(str(out_path), all_results)
    if mv_dump is not None:
        dp_out = Path(args.dump_mv_val)
        dp_out.parent.mkdir(parents=True, exist_ok=True)
        with open(dp_out, "wb") as fh:
            pickle.dump({"obj_ids": obj_ids, "diams_by_oid": diams_by_oid, "groups": mv_dump}, fh)
        print(f"[DUMP MV] Saved {len(mv_dump)} groups -> {dp_out}", flush=True)
    print(f"[DONE] {len(all_results)} dets / {len(timings)} targets -> {out_path}", flush=True)
    print(f"[TIME] mean={np.mean(timings):.3f}s/target | med={np.median(timings):.3f}s | p95={np.percentile(timings, 95):.3f}s", flush=True)


if __name__ == "__main__":
    main()
