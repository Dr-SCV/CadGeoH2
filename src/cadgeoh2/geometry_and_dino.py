#!/usr/bin/env python3
"""
BOP-Industrial Track 11 (Unseen 2D Detection / Segmentation) v4.

Major upgrades over v3:
  1. Unified Open-Vocab Proposer:
       gdino_base | mm_gdino_large | llmdet_large | fusion_llmdet_gdino
  2. 2x2 Overlapping Tiled Proposals (--tiled):
       Full image + 4 overlapping 58% tiles -> attacks AP_medium on 2K/1.5K images.
  3. Adaptive Dark-Image Rescue (--dark_rescue):
       Global rule (img_rgb.mean() < 60): gamma=0.6 + CLAHE L-channel lift for proposer/SAM.
  4. DINOv3 + Multi-Resolution + Optional Dual-Backbone Ensemble:
       timm dynamic_img_size=True supports DINOv2 (patch 14, sz 224/336) and DINOv3 (patch 16, sz 256/384).
  5. Depth-to-Surface-Normal Dual-Modality CAD Onboarding & Matching (--use_normals):
       Vector-consistent in-plane rotation of (Nx, Ny, Nz) normal maps + GPU edge-preserving real normals.
  6. Dense-Pile Post-Processing:
       Separate same-class NMS (--same_nms_iou) & cross-class NMS (--cross_nms_iou),
       top-k class retention (--top_k_cls / --top_k_ratio), low --score_thr=0.01.
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import timm
import torch
import torch.nn.functional as F
import trimesh
from PIL import Image
from pycocotools import mask as mask_utils
from torchvision.ops import nms
from tqdm import tqdm

from cadgeoh2.paths import ensure_third_party_on_path, get_bop_path, get_cache_dir, get_output_dir, resolve_sam_path

ensure_third_party_on_path(need_h2=False, need_bop=True)
from bop_toolkit_lib import dataset_params, inout

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

DEFAULT_PROMPT = "object . part . tool . metal piece . cylinder . bar ."
DEFAULT_LABELS = ["object", "part", "tool", "metal piece", "cylinder", "bar"]

PROPOSER_IDS = {
    "gdino_base": "IDEA-Research/grounding-dino-base",
    "mm_gdino_large": "openmmlab-community/mm_grounding_dino_large_all",
    "llmdet_large": "iSEE-Laboratory/llmdet_large",
}


def look_at_camera_pose(eye: np.ndarray, target: np.ndarray, up: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    z_axis = eye - target
    z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-8)
    if abs(np.dot(z_axis, up)) > 0.99:
        up = np.array([0.0, 1.0, 0.0])
    x_axis = np.cross(up, z_axis)
    x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)
    y_axis = np.cross(z_axis, x_axis)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = eye
    return pose


def lift_dark_image(img_rgb: np.ndarray, mean_thr: float = 60.0, gamma: float = 0.6) -> tuple[np.ndarray, bool]:
    """Global adaptive contrast rescue for underexposed images."""
    if float(img_rgb.mean()) >= mean_thr:
        return img_rgb, False
    lut = np.array([min(255, int(((i / 255.0) ** gamma) * 255.0)) for i in range(256)], dtype=np.uint8)
    g = cv2.LUT(img_rgb, lut)
    lab = cv2.cvtColor(g, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)
    return out, True


@torch.inference_mode()
def depth_to_normal_rgb_gpu(
    depth_mm_t: torch.Tensor,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    is_real: bool = False,
    min_z: float = 10.0,
    smooth_dz: float = 15.0,
    diff_dz: float = 25.0,
    onesided: bool = False,
):
    """
    Convert depth map [H, W] (mm) to camera-space surface normal RGB [3, H, W] in [0, 1]
    and valid mask [H, W] bool. Camera coords: +X right, +Y down, +Z forward.
    Visible surfaces have Nz >= 0.
    """
    H, W = depth_mm_t.shape
    z = depth_mm_t.float()
    valid_z = (z > min_z) & torch.isfinite(z)

    if is_real:
        # Edge-preserving 3x3 masked averaging (only neighbors within smooth_dz mm)
        z_pad = F.pad(z.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0).squeeze(0)
        v_pad = F.pad(valid_z.float().unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0).squeeze(0).squeeze(0) > 0.5
        z_sum = torch.zeros_like(z)
        w_sum = torch.zeros_like(z)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                zn = z_pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
                vn = v_pad[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
                w = (vn & ((zn - z).abs() < smooth_dz)).float()
                if dy == 0 and dx == 0:
                    w = w * 2.0
                z_sum += zn * w
                w_sum += w
        z = torch.where((valid_z & (w_sum > 0)), z_sum / w_sum.clamp_min(1e-6), z)

    ys = torch.arange(H, device=z.device, dtype=torch.float32)[:, None]
    xs = torch.arange(W, device=z.device, dtype=torch.float32)[None, :]
    X = (xs - cx) * z / max(fx, 1e-3)
    Y = (ys - cy) * z / max(fy, 1e-3)
    P = torch.stack([X, Y, z], dim=0)  # [3, H, W]

    # Central differences padded by replication at borders
    P_pad = F.pad(P.unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0)
    z_pad = F.pad(z.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0).squeeze(0)
    v_pad = F.pad(valid_z.float().unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode="constant", value=0.0).squeeze(0).squeeze(0) > 0.5

    if onesided:
        # One-sided + central fallback along u (x) and v (y) recovers sparse edge/hole normals (+53% on IPD!)
        vr = v_pad[1:1 + H, 2:2 + W] & ((z_pad[1:1 + H, 2:2 + W] - z).abs() < diff_dz)
        vl = v_pad[1:1 + H, 0:W] & ((z_pad[1:1 + H, 0:W] - z).abs() < diff_dz)
        vd = v_pad[2:2 + H, 1:1 + W] & ((z_pad[2:2 + H, 1:1 + W] - z).abs() < diff_dz)
        vu = v_pad[0:H, 1:1 + W] & ((z_pad[0:H, 1:1 + W] - z).abs() < diff_dz)

        dP_r = P_pad[:, 1:1 + H, 2:2 + W] - P
        dP_l = P - P_pad[:, 1:1 + H, 0:W]
        dP_u = torch.where((vr & vl).unsqueeze(0), 0.5 * (dP_r + dP_l), torch.where(vr.unsqueeze(0), dP_r, dP_l))

        dP_d = P_pad[:, 2:2 + H, 1:1 + W] - P
        dP_t = P - P_pad[:, 0:H, 1:1 + W]
        dP_v = torch.where((vd & vu).unsqueeze(0), 0.5 * (dP_d + dP_t), torch.where(vd.unsqueeze(0), dP_d, dP_t))

        valid_n = valid_z & (vr | vl) & (vd | vu)
    else:
        dP_u = 0.5 * (P_pad[:, 1:1 + H, 2:2 + W] - P_pad[:, 1:1 + H, 0:W])
        dP_v = 0.5 * (P_pad[:, 2:2 + H, 1:1 + W] - P_pad[:, 0:H, 1:1 + W])

        # Fall back to valid central diff check
        vu = v_pad[1:1 + H, 2:2 + W] & v_pad[1:1 + H, 0:W] & ((z_pad[1:1 + H, 2:2 + W] - z_pad[1:1 + H, 0:W]).abs() < diff_dz)
        vv = v_pad[2:2 + H, 1:1 + W] & v_pad[0:H, 1:1 + W] & ((z_pad[2:2 + H, 1:1 + W] - z_pad[0:H, 1:1 + W]).abs() < diff_dz)
        valid_n = valid_z & vu & vv

    # cross(dP_v, dP_u)
    nx = dP_v[1] * dP_u[2] - dP_v[2] * dP_u[1]
    ny = dP_v[2] * dP_u[0] - dP_v[0] * dP_u[2]
    nz = dP_v[0] * dP_u[1] - dP_v[1] * dP_u[0]
    norm = (nx * nx + ny * ny + nz * nz).clamp_min(1e-12).sqrt()
    nx, ny, nz = nx / norm, ny / norm, nz / norm

    # Ensure camera-facing Nz >= 0
    flip = torch.where(nz < 0.0, -1.0, 1.0)
    nx, ny, nz = nx * flip, ny * flip, nz * flip

    n_vec = torch.stack([nx, ny, nz], dim=0)
    rgb = (0.5 * n_vec + 0.5).clamp(0.0, 1.0) * valid_n.unsqueeze(0).float()
    return rgb, valid_n


def rotate_batch_gpu(c_t: torch.Tensor, m_t: torch.Tensor, n_inplane: int):
    """In-plane affine rotation of square RGB template crops on GPU."""
    if n_inplane <= 1:
        return c_t, m_t
    if n_inplane == 4:
        c_rot = torch.cat([torch.rot90(c_t, k, dims=(2, 3)) for k in range(4)], dim=0)
        m_rot = torch.cat([torch.rot90(m_t, k, dims=(2, 3)) for k in range(4)], dim=0)
        return c_rot, m_rot
    V = c_t.shape[0]
    c_list, m_list = [], []
    for k in range(n_inplane):
        if k == 0:
            c_list.append(c_t)
            m_list.append(m_t)
            continue
        ang = 2.0 * math.pi * k / n_inplane  # CCW in image coords
        ca, sa = math.cos(ang), math.sin(ang)
        theta = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0]], device=c_t.device, dtype=torch.float32).unsqueeze(0).expand(V, -1, -1)
        grid = F.affine_grid(theta, c_t.shape, align_corners=False)
        c_list.append(F.grid_sample(c_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False))
        m_list.append((F.grid_sample(m_t, grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5).float())
    return torch.cat(c_list, dim=0), torch.cat(m_list, dim=0)


def rotate_batch_gpu_normals(n_rgb_t: torch.Tensor, m_t: torch.Tensor, n_inplane: int):
    """
    In-plane CCW rotation of surface-normal RGB maps [V, 3, H, W] in [0, 1] AND
    consistent rotation of the physical (Nx, Ny) vector components!
    """
    if n_inplane <= 1:
        return n_rgb_t, m_t
    V = n_rgb_t.shape[0]
    n_list, m_list = [], []
    for k in range(n_inplane):
        if k == 0:
            n_list.append(n_rgb_t)
            m_list.append(m_t)
            continue
        ang = 2.0 * math.pi * k / n_inplane  # CCW matching torch.rot90(k)
        ca, sa = math.cos(ang), math.sin(ang)
        if n_inplane == 4:
            nr = torch.rot90(n_rgb_t, k, dims=(2, 3))
            mr = torch.rot90(m_t, k, dims=(2, 3))
        else:
            theta = torch.tensor([[ca, -sa, 0.0], [sa, ca, 0.0]], device=n_rgb_t.device, dtype=torch.float32).unsqueeze(0).expand(V, -1, -1)
            grid = F.affine_grid(theta, n_rgb_t.shape, align_corners=False)
            nr = F.grid_sample(n_rgb_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            mr = (F.grid_sample(m_t, grid, mode="nearest", padding_mode="zeros", align_corners=False) > 0.5).float()
        # Rotate normal vector (Nx, Ny) in image coords (x right, y down) CCW by ang:
        #   Nx_out =  cos * Nx_in + sin * Ny_in
        #   Ny_out = -sin * Nx_in + cos * Ny_in
        vec = nr * 2.0 - 1.0
        nx_in, ny_in, nz_in = vec[:, 0:1], vec[:, 1:2], vec[:, 2:3]
        nx_out = ca * nx_in + sa * ny_in
        ny_out = -sa * nx_in + ca * ny_in
        v_rot = torch.cat([nx_out, ny_out, nz_in], dim=1)
        v_rot = F.normalize(v_rot, dim=1, eps=1e-6)
        nr_out = (0.5 * v_rot + 0.5).clamp(0.0, 1.0) * mr
        n_list.append(nr_out)
        m_list.append(mr)
    return torch.cat(n_list, dim=0), torch.cat(m_list, dim=0)


def verify_normal_rotation_consistency():
    """Unit test: tilted plane rotated 90 deg CCW must match normals recomputed from rotated depth."""
    H = W = 64
    yy, xx = torch.meshgrid(torch.arange(H, device="cuda", dtype=torch.float32), torch.arange(W, device="cuda", dtype=torch.float32), indexing="ij")
    # Plane where Z decreases to the right -> camera-facing normal has Nx > 0, Ny = 0
    z = 500.0 - 2.0 * (xx - W * 0.5)
    n_orig, v_orig = depth_to_normal_rgb_gpu(z, fx=100.0, fy=100.0, cx=W * 0.5, cy=H * 0.5, is_real=False)
    # Recompute from depth rotated 90 deg CCW (k=1)
    z_rot90 = torch.rot90(z, k=1, dims=(0, 1))
    n_ref, v_ref = depth_to_normal_rgb_gpu(z_rot90, fx=100.0, fy=100.0, cx=W * 0.5, cy=H * 0.5, is_real=False)
    # Rotate normal image using our function (k=1 of n_inplane=4)
    n_rot, _ = rotate_batch_gpu_normals(n_orig.unsqueeze(0), v_orig.float().unsqueeze(0).unsqueeze(0), n_inplane=4)
    n_got = n_rot[1]
    # Compare interior (away from boundary padding)
    err = (n_got[:, 8:-8, 8:-8] - n_ref[:, 8:-8, 8:-8]).abs().max().item()
    # Also check tilt direction: right-facing (Nx>0) rotated 90 CCW -> up-facing (Ny<0)
    ny_center = float(n_got[1, H // 2, W // 2].item() * 2.0 - 1.0)
    assert err < 0.03 and ny_center < -0.3, f"Normal rotation unit test FAILED: err={err:.4f}, ny_center={ny_center:.4f}"


def square_crop_cpu(img_rgb: np.ndarray, mask: np.ndarray, out_size: int = 256, pad_ratio: float = 1.15, bg_val: int = 0):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return np.full((out_size, out_size, 3), bg_val, dtype=np.uint8), np.zeros((out_size, out_size), dtype=bool)
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    h, w = img_rgb.shape[:2]
    side = max(int(max(x2 - x1, y2 - y1) * pad_ratio), 8)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    sx1, sy1 = int(round(cx - side * 0.5)), int(round(cy - side * 0.5))
    sx2, sy2 = sx1 + side, sy1 + side
    canvas = np.full((side, side, 3), bg_val, dtype=np.uint8)
    mcanvas = np.zeros((side, side), dtype=np.uint8)
    ix1, iy1, ix2, iy2 = max(sx1, 0), max(sy1, 0), min(sx2, w), min(sy2, h)
    if ix2 > ix1 and iy2 > iy1:
        sub_m = mask[iy1:iy2, ix1:ix2]
        patch = canvas[iy1 - sy1:iy2 - sy1, ix1 - sx1:ix2 - sx1]
        patch[sub_m] = img_rgb[iy1:iy2, ix1:ix2][sub_m]
        mcanvas[iy1 - sy1:iy2 - sy1, ix1 - sx1:ix2 - sx1] = sub_m.astype(np.uint8)
    crop_img = cv2.resize(canvas, (out_size, out_size), interpolation=cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR)
    crop_mask = cv2.resize(mcanvas, (out_size, out_size), interpolation=cv2.INTER_NEAREST) > 0
    return crop_img, crop_mask


def render_cad_templates(ply_path: Path, n_subdiv: int = 1, render_size: int = 256, bg_val: int = 0, render_normals: bool = False):
    mesh = trimesh.load(str(ply_path), force="mesh")
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(0.001)  # mm -> m for pyrender
    diam = float(np.linalg.norm(mesh.extents))
    radius = max(diam * 0.5, 1e-4)

    has_color = hasattr(mesh.visual, "kind") and mesh.visual.kind in ("vertex", "face", "texture")
    if has_color:
        pr_mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    else:
        mat = pyrender.MetallicRoughnessMaterial(
            baseColorFactor=[0.78, 0.78, 0.78, 1.0],
            metallicFactor=0.35,
            roughnessFactor=0.45,
        )
        pr_mesh = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=False)

    viewpoints = np.asarray(trimesh.creation.icosphere(subdivisions=n_subdiv, radius=1.0).vertices, dtype=np.float32)
    fov = np.deg2rad(35.0)
    dist = (radius / math.sin(fov * 0.5)) * 1.15
    cam = pyrender.PerspectiveCamera(yfov=fov, aspectRatio=1.0, znear=max(dist * 0.1, 0.01), zfar=dist * 4.0)
    f_px = float(render_size) / (2.0 * math.tan(fov * 0.5))
    c_px = float(render_size) * 0.5

    scene = pyrender.Scene(bg_color=[bg_val / 255.0] * 3 + [1.0], ambient_light=[0.35, 0.35, 0.35])
    scene.add(pr_mesh)
    cam_node = scene.add(cam, pose=np.eye(4))
    key_light = scene.add(pyrender.DirectionalLight(color=[1.0, 1.0, 1.0], intensity=3.2), pose=np.eye(4))
    fill_light = scene.add(pyrender.DirectionalLight(color=[0.9, 0.9, 0.9], intensity=1.4), pose=np.eye(4))

    renderer = pyrender.OffscreenRenderer(render_size, render_size)
    crops, masks = [], []
    norm_crops = [] if render_normals else None
    for vp in viewpoints:
        eye = vp * dist
        pose = look_at_camera_pose(eye, np.zeros(3, dtype=np.float32))
        scene.set_pose(cam_node, pose)
        scene.set_pose(key_light, look_at_camera_pose(eye + pose[:3, 0] * dist * 0.4 + pose[:3, 1] * dist * 0.4, np.zeros(3, dtype=np.float32)))
        scene.set_pose(fill_light, look_at_camera_pose(eye - pose[:3, 0] * dist * 0.5 - pose[:3, 1] * dist * 0.2, np.zeros(3, dtype=np.float32)))
        color, depth = renderer.render(scene)
        m_full = depth > 0
        c, m = square_crop_cpu(color, m_full, out_size=render_size, pad_ratio=1.15, bg_val=bg_val)
        crops.append(c)
        masks.append(m)
        if render_normals:
            d_mm_t = torch.from_numpy((depth * 1000.0).astype(np.float32)).cuda()
            n_rgb_t, n_val_t = depth_to_normal_rgb_gpu(d_mm_t, f_px, f_px, c_px, c_px, is_real=False, min_z=1.0, diff_dz=max(diam * 1000.0 * 0.25, 25.0))
            n_np = (n_rgb_t.permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
            nc, _ = square_crop_cpu(n_np, m_full, out_size=render_size, pad_ratio=1.15, bg_val=0)
            norm_crops.append(nc)
    renderer.delete()
    if render_normals:
        return np.stack(crops), np.stack(masks), np.stack(norm_crops)
    return np.stack(crops), np.stack(masks), None


@torch.inference_mode()
def gpu_square_crops(img_t: torch.Tensor, masks_t: torch.Tensor, boxes_xyxy: torch.Tensor, out_size: int = 256, pad_ratio: float = 1.15, bg_val: float = 0.0):
    N = boxes_xyxy.shape[0]
    _, H, W = img_t.shape
    cx = 0.5 * (boxes_xyxy[:, 0] + boxes_xyxy[:, 2])
    cy = 0.5 * (boxes_xyxy[:, 1] + boxes_xyxy[:, 3])
    bw = (boxes_xyxy[:, 2] - boxes_xyxy[:, 0]).clamp_min(1.0)
    bh = (boxes_xyxy[:, 3] - boxes_xyxy[:, 1]).clamp_min(1.0)
    side = (torch.maximum(bw, bh) * pad_ratio).clamp_min(8.0)

    lin = torch.linspace(-0.5, 0.5, out_size, device=img_t.device, dtype=torch.float32)
    gx = cx[:, None, None] + side[:, None, None] * lin[None, None, :]
    gy = cy[:, None, None] + side[:, None, None] * lin[None, :, None]
    grid_x = (gx + 0.5) * (2.0 / W) - 1.0
    grid_y = (gy + 0.5) * (2.0 / H) - 1.0
    grid = torch.stack([grid_x.expand(N, out_size, out_size), grid_y.expand(N, out_size, out_size)], dim=-1)

    chunk = 64
    crops_out, masks_out = [], []
    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        g = grid[s:e]
        b = e - s
        m = masks_t[s:e].float().unsqueeze(1)
        cm = F.grid_sample(m, g, mode="nearest", padding_mode="zeros", align_corners=False)
        ci = F.grid_sample(img_t.unsqueeze(0).expand(b, -1, -1, -1), g, mode="bilinear", padding_mode="zeros", align_corners=False)
        cm_bin = (cm > 0.5).float()
        crops_out.append(ci * cm_bin + bg_val * (1.0 - cm_bin))
        masks_out.append(cm_bin)
    return torch.cat(crops_out, dim=0), torch.cat(masks_out, dim=0)


@torch.inference_mode()
def gpu_mask_geom_stats(masks_t: torch.Tensor, depth_mm_t: torch.Tensor, f_mean: float, ds: int = 4):
    N, H, W = masks_t.shape
    Hs, Ws = H // ds, W // ds
    m_s = F.interpolate(masks_t.float().unsqueeze(1), size=(Hs, Ws), mode="nearest").squeeze(1)
    d_s = F.interpolate(depth_mm_t.unsqueeze(0).unsqueeze(0), size=(Hs, Ws), mode="nearest").squeeze(0).squeeze(0)
    d_valid = (d_s > 100.0).float()

    ys = torch.arange(Hs, device=masks_t.device, dtype=torch.float32) * ds
    xs = torch.arange(Ws, device=masks_t.device, dtype=torch.float32) * ds
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    m_flat = m_s.flatten(1)
    area = m_flat.sum(dim=1).clamp_min(1.0)
    xf = xx.flatten()
    yf = yy.flatten()
    mx = (m_flat @ xf) / area
    my = (m_flat @ yf) / area
    dx = xf[None, :] - mx[:, None]
    dy = yf[None, :] - my[:, None]

    vx = torch.empty(N, device=masks_t.device, dtype=torch.float32)
    vy = torch.empty(N, device=masks_t.device, dtype=torch.float32)
    vxy = torch.empty(N, device=masks_t.device, dtype=torch.float32)
    z_mean = torch.empty(N, device=masks_t.device, dtype=torch.float32)
    z_std = torch.empty(N, device=masks_t.device, dtype=torch.float32)
    z_cnt = torch.empty(N, device=masks_t.device, dtype=torch.float32)
    z_cov = torch.empty(N, device=masks_t.device, dtype=torch.float32)

    df = d_s.flatten()
    dvf = d_valid.flatten()
    for s in range(0, N, 64):
        e = min(s + 64, N)
        mf = m_flat[s:e]
        a = area[s:e]
        dxc = dx[s:e]
        dyc = dy[s:e]
        vx[s:e] = (mf * dxc * dxc).sum(dim=1) / a
        vy[s:e] = (mf * dyc * dyc).sum(dim=1) / a
        vxy[s:e] = (mf * dxc * dyc).sum(dim=1) / a

        w = mf * dvf[None, :]
        wc = w.sum(dim=1)
        z_cnt[s:e] = wc
        z_cov[s:e] = wc / a
        w_safe = wc.clamp_min(1.0)
        zm = (w @ df) / w_safe
        z_mean[s:e] = zm
        zv = (w * (df[None, :] - zm[:, None]).square()).sum(dim=1) / w_safe
        z_std[s:e] = zv.clamp_min(0.0).sqrt()

    tr = 0.5 * (vx + vy)
    disc = ((0.5 * (vx - vy)).square() + vxy.square()).clamp_min(0.0).sqrt()
    lam1 = (tr + disc).clamp_min(1e-3)
    lam2 = (tr - disc).clamp_min(1e-3)
    sqrt12 = 3.4641016
    L_px = sqrt12 * lam1.sqrt()
    W_px = sqrt12 * lam2.sqrt()

    scale = z_mean / max(f_mean, 1.0)
    est_L = torch.where(z_cnt >= 5, L_px * scale, torch.full_like(L_px, -1.0))
    est_W = torch.where(z_cnt >= 5, W_px * scale, torch.full_like(W_px, -1.0))
    est_zstd = torch.where(z_cnt >= 5, z_std, torch.full_like(z_std, 999.0))
    return est_L.cpu().numpy(), est_W.cpu().numpy(), est_zstd.cpu().numpy(), z_cov.cpu().numpy()


def geom3d_weights(est_L: np.ndarray, est_W: np.ndarray, diams: np.ndarray, exts_sorted: np.ndarray):
    N = len(est_L)
    C = len(diams)
    valid = (est_L > 0)[:, None]
    s_min_b = np.broadcast_to(exts_sorted[None, :, 0], (N, C))
    s_mid_b = np.broadcast_to(exts_sorted[None, :, 1], (N, C))
    diam_b = np.broadcast_to(diams[None, :], (N, C))
    L = np.broadcast_to(np.maximum(est_L[:, None], 1e-3), (N, C))
    W = np.broadcast_to(np.maximum(est_W[:, None], 1e-3), (N, C))

    pen = np.zeros((N, C), dtype=np.float32)
    too_long = L > 1.32 * diam_b
    too_short = L < 0.28 * s_mid_b
    pen[too_long] += ((np.log(L[too_long] / (1.32 * diam_b[too_long]))) / 0.28) ** 2
    pen[too_short] += ((np.log(L[too_short] / (0.28 * s_mid_b[too_short]))) / 0.40) ** 2
    too_wide = W > 1.35 * s_mid_b
    too_thin = W < 0.22 * s_min_b
    pen[too_wide] += ((np.log(W[too_wide] / (1.35 * s_mid_b[too_wide]))) / 0.30) ** 2
    pen[too_thin] += ((np.log(W[too_thin] / (0.22 * s_min_b[too_thin]))) / 0.45) ** 2
    w = np.exp(-pen)
    return np.where(valid, w, 0.80).astype(np.float32)


class DinoEncoder:
    def __init__(self, model_name: str, img_size: int = 256, device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.img_size = img_size
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True)
        self.model.eval().to(device)
        self.num_prefix = getattr(self.model, "num_prefix_tokens", 5)
        self.patch_size = self.model.patch_embed.patch_size[0]
        assert img_size % self.patch_size == 0, f"img_size {img_size} must be divisible by patch_size {self.patch_size}"
        cfg = self.model.pretrained_cfg
        mean = cfg.get("mean", (0.485, 0.456, 0.406))
        std = cfg.get("std", (0.229, 0.224, 0.225))
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)

    @torch.inference_mode()
    def encode_tensors(self, crops: torch.Tensor, crop_masks: torch.Tensor, batch_size: int = 64, patch_coverage: float = 0.5):
        n = crops.shape[0]
        cls_l, gem_l, pat_l, val_l = [], [], [], []
        for s in range(0, n, batch_size):
            x = (crops[s:s + batch_size] - self.mean) / self.std
            cm = crop_masks[s:s + batch_size]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                feats = self.model.forward_features(x)
            feats = feats.float()
            cls_tok = feats[:, 0]
            patches = feats[:, self.num_prefix:]
            gem_tok = patches.clamp_min(1e-6).pow(1.5).mean(dim=1).pow(1.0 / 1.5)
            valid = F.avg_pool2d(cm, self.patch_size, self.patch_size).flatten(1) > patch_coverage
            pat_norm = (F.normalize(patches, dim=-1) * valid.unsqueeze(-1).float()).half()
            cls_l.append(cls_tok)
            gem_l.append(gem_tok)
            pat_l.append(pat_norm)
            val_l.append(valid)
        return {
            "cls": torch.cat(cls_l, dim=0),
            "gem": torch.cat(gem_l, dim=0),
            "patches": torch.cat(pat_l, dim=0),
            "valid": torch.cat(val_l, dim=0),
        }


def onboard_dataset(dataset_dir: Path, encoder: DinoEncoder, cache_path: Path, n_subdiv: int = 1, n_inplane: int = 4, bg_val: int = 0, use_normals: bool = False):
    if cache_path.exists():
        bank = torch.load(cache_path, map_location="cpu", weights_only=False)
        if (not use_normals) or ("norm_cls" in bank):
            print(f"[CACHE] Loaded template bank from {cache_path} (normals={'norm_cls' in bank})", flush=True)
            return bank

    models_info = json.loads((dataset_dir / "models" / "models_info.json").read_text())
    obj_ids = sorted(int(k) for k in models_info.keys())
    bank = {
        "obj_ids": obj_ids, "diameters_mm": {}, "extents_sorted_mm": {},
        "cls": {}, "gem": {}, "patches": {}, "valid": {}, "onboard_time_s": {},
    }
    if use_normals:
        bank.update({"norm_cls": {}, "norm_gem": {}, "norm_patches": {}, "norm_valid": {}})

    t_all = time.perf_counter()
    bs = 32 if ("huge" in encoder.model_name or "giant" in encoder.model_name or encoder.img_size >= 336) else 64
    for oid in obj_ids:
        t0 = time.perf_counter()
        ply = dataset_dir / "models" / f"obj_{oid:06d}.ply"
        crops_np, masks_np, norm_crops_np = render_cad_templates(
            ply, n_subdiv=n_subdiv, render_size=encoder.img_size, bg_val=bg_val, render_normals=use_normals
        )
        c_t = torch.from_numpy(crops_np).cuda().permute(0, 3, 1, 2).float() / 255.0
        m_t = torch.from_numpy(masks_np).cuda().float().unsqueeze(1)
        c_rot, m_rot = rotate_batch_gpu(c_t, m_t, n_inplane=n_inplane)
        enc = encoder.encode_tensors(c_rot, m_rot, batch_size=bs)
        bank["cls"][oid] = enc["cls"].cpu()
        bank["gem"][oid] = enc["gem"].cpu()
        bank["patches"][oid] = enc["patches"].cpu()
        bank["valid"][oid] = enc["valid"].cpu()

        if use_normals:
            n_t = torch.from_numpy(norm_crops_np).cuda().permute(0, 3, 1, 2).float() / 255.0
            n_rot, nm_rot = rotate_batch_gpu_normals(n_t, m_t, n_inplane=n_inplane)
            enc_n = encoder.encode_tensors(n_rot, nm_rot, batch_size=bs)
            bank["norm_cls"][oid] = enc_n["cls"].cpu()
            bank["norm_gem"][oid] = enc_n["gem"].cpu()
            bank["norm_patches"][oid] = enc_n["patches"].cpu()
            bank["norm_valid"][oid] = enc_n["valid"].cpu()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        mi = models_info[str(oid)]
        bank["diameters_mm"][oid] = float(mi["diameter"])
        bank["extents_sorted_mm"][oid] = sorted([float(mi["size_x"]), float(mi["size_y"]), float(mi["size_z"])])
        bank["onboard_time_s"][oid] = dt
        print(f"  [ONBOARD] obj_{oid:06d}: {c_rot.shape[0]} views (norm={use_normals}), diam={mi['diameter']:.1f}mm, {dt:.2f}s", flush=True)

    print(f"[ONBOARD] Total {len(obj_ids)} objs in {time.perf_counter()-t_all:.2f}s (max {max(bank['onboard_time_s'].values()):.2f}s/obj)")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bank, cache_path)
    return bank


class TanimotoMuseScorer:
    def __init__(self, bank: dict, key_prefix: str = "", device: str = "cuda", global_views: int = 5, global_weight: float = 0.5, abs_weight: float = 0.8, temp: float = 0.02, obj_pow: float = 0.1):
        self.obj_ids = bank["obj_ids"]
        self.C = len(self.obj_ids)
        self.t_cls = torch.stack([bank[f"{key_prefix}cls"][o] for o in self.obj_ids], dim=0).to(device)
        self.t_gem = torch.stack([bank[f"{key_prefix}gem"][o] for o in self.obj_ids], dim=0).to(device)
        self.t_patches = torch.stack([bank[f"{key_prefix}patches"][o] for o in self.obj_ids], dim=0).to(device)
        self.V = self.t_cls.shape[1]
        self.D = self.t_cls.shape[2]
        self.ref_cls = self.t_cls.reshape(-1, self.D)
        self.ref_gem = self.t_gem.reshape(-1, self.D)
        self.sq_cls = self.ref_cls.square().sum(-1)[None]
        self.sq_gem = self.ref_gem.square().sum(-1)[None]
        self.semantic = F.normalize(self.ref_cls, dim=-1).T.contiguous()
        self.obj_idx = torch.arange(self.C, device=device)[None, :, None]
        self.global_views = min(global_views, self.V)
        self.global_weight = global_weight
        self.abs_weight = abs_weight
        self.temp = temp
        self.obj_pow = obj_pow
        self.diams = np.array([bank["diameters_mm"][o] for o in self.obj_ids], dtype=np.float32)
        self.exts = np.array([bank["extents_sorted_mm"][o] for o in self.obj_ids], dtype=np.float32)

    @torch.inference_mode()
    def score_combined(self, query: dict, matching_batch: int = 8):
        """Return raw [N, C] combined Tanimoto+local patch similarity tensor on GPU."""
        N = query["cls"].shape[0]
        sem_cos = (F.normalize(query["cls"], dim=-1) @ self.semantic).reshape(N, self.C, self.V)

        def tanimoto(q, r, r_sq):
            dot = q @ r.T
            denom = (q.square().sum(-1, keepdim=True) + r_sq - dot).clamp_min(1e-6)
            return (dot / denom).reshape(N, self.C, self.V)

        per_view = 0.5 * (tanimoto(query["cls"], self.ref_cls, self.sq_cls) + tanimoto(query["gem"], self.ref_gem, self.sq_gem))
        topk_idx = torch.topk(per_view, k=self.global_views, dim=-1).indices
        selected = torch.cat([topk_idx, sem_cos.argmax(dim=-1, keepdim=True)], dim=-1)

        local_list = []
        q_pat = query["patches"]
        q_cnt = query["valid"].sum(dim=-1).clamp_min(1).float()
        for s in range(0, N, matching_batch):
            e = min(s + matching_batch, N)
            ref_p = self.t_patches[self.obj_idx, selected[s:e]]
            sim = torch.einsum("bpd,bckqd->bckpq", q_pat[s:e], ref_p)
            max_sim = sim.amax(dim=-1).float().sum(dim=-1) / q_cnt[s:e, None, None]
            local_list.append(max_sim.clamp(0.0, 1.0))
        local = torch.cat(local_list, dim=0)
        gathered_global = torch.gather(per_view, -1, selected)
        combined = (self.global_weight * gathered_global + (1.0 - self.global_weight) * local).amax(dim=-1)
        return combined

    @torch.inference_mode()
    def finalize_scores(self, combined: torch.Tensor, objectness: torch.Tensor):
        rel = F.softmax(combined / self.temp, dim=-1)
        scores = objectness.clamp_min(1e-6).pow(self.obj_pow)[:, None] * (self.abs_weight * combined + (1.0 - self.abs_weight) * rel)
        return scores.cpu().numpy(), combined.cpu().numpy()


def gpu_mask_nms_class_aware(masks_t: torch.Tensor, scores_np: np.ndarray, cls_np: np.ndarray, same_iou: float = 0.50, cross_iou: float = 0.72):
    """Separate same-class NMS (tight) vs cross-class NMS (looser for dense piles)."""
    N = len(scores_np)
    if N == 0:
        return []
    order = np.argsort(-scores_np)
    _, H, W = masks_t.shape
    m_small = F.interpolate(masks_t.float().unsqueeze(1), size=(max(H // 4, 16), max(W // 4, 16)), mode="nearest").squeeze(1).flatten(1)
    m_ord = m_small[torch.from_numpy(order).to(masks_t.device)]
    areas = m_ord.sum(dim=1)
    inter = m_ord @ m_ord.T
    iou = (inter / (areas[:, None] + areas[None, :] - inter).clamp_min(1.0)).cpu().numpy()

    cls_ord = cls_np[order]
    suppressed = np.zeros(N, dtype=bool)
    keep = []
    for i in range(N):
        if suppressed[i]:
            continue
        keep.append(int(order[i]))
        ci = cls_ord[i]
        same_m = cls_ord[i + 1:] == ci
        thr = np.where(same_m, same_iou, cross_iou)
        suppressed[i + 1:] |= iou[i, i + 1:] > thr
    return keep


def to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    if img.dtype == np.uint16:
        mx = float(img.max())
        if mx > 255.0:
            p_lo, p_hi = np.percentile(img, [0.5, 99.8])
            if p_hi > p_lo:
                img = np.clip((img.astype(np.float32) - p_lo) / (p_hi - p_lo) * 255.0, 0, 255).astype(np.uint8)
            else:
                img = np.clip(img / 256.0, 0, 255).astype(np.uint8)
        else:
            img = img.astype(np.uint8)
    elif img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        return np.repeat(img[..., None], 3, axis=2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_bop_targets(targets_path: Path):
    raw = inout.load_json(str(targets_path))
    out, seen = [], set()
    for e in raw:
        sid = int(e["scene_id"])
        im_field = e["im_id"]
        if isinstance(im_field, list):
            im_id = int(im_field[0][1])
            sensor = str(im_field[0][0])
        else:
            im_id = int(im_field)
            sensor = None
        key = (sid, im_id)
        if key not in seen:
            seen.add(key)
            out.append((sid, im_id, sensor))
    return out


def resolve_image_paths(scene_dir: Path, sensor: str, modality: str, im_id: int):
    exts = (".png", ".tif", ".tiff", ".jpg")
    im_path = None
    for ext in exts:
        cand = scene_dir / f"{modality}_{sensor}" / f"{im_id:06d}{ext}"
        if cand.exists():
            im_path = cand
            break
    if im_path is None:
        alt = "gray" if modality == "rgb" else "rgb"
        for ext in exts:
            cand = scene_dir / f"{alt}_{sensor}" / f"{im_id:06d}{ext}"
            if cand.exists():
                im_path = cand
                break
    depth_path = None
    for ext in exts:
        cand = scene_dir / f"depth_{sensor}" / f"{im_id:06d}{ext}"
        if cand.exists():
            depth_path = cand
            break
    cam_path = scene_dir / f"scene_camera_{sensor}.json"
    return im_path, depth_path, cam_path


def mask_to_rle(mask_bool: np.ndarray):
    rle = mask_utils.encode(np.asfortranarray(mask_bool.astype(np.uint8)))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def tight_boxes_from_masks_gpu(masks_t: torch.Tensor, min_area: int = 120, max_area_frac: float = 0.35, min_side: int = 10, max_aspect: float = 30.0):
    N, H, W = masks_t.shape
    if N == 0:
        return [], torch.zeros((0, 4), device=masks_t.device)
    img_area = float(H * W)
    areas = masks_t.flatten(1).sum(dim=1)
    xs_idx = torch.arange(W, device=masks_t.device, dtype=torch.float32)
    ys_idx = torch.arange(H, device=masks_t.device, dtype=torch.float32)
    keep_idx, boxes = [], []
    for i in range(N):
        a = int(areas[i].item())
        if a < min_area or a > max_area_frac * img_area:
            continue
        m = masks_t[i]
        xs = xs_idx[m.any(dim=0)]
        ys = ys_idx[m.any(dim=1)]
        if xs.numel() == 0 or ys.numel() == 0:
            continue
        x1, x2 = float(xs[0].item()), float(xs[-1].item()) + 1.0
        y1, y2 = float(ys[0].item()), float(ys[-1].item()) + 1.0
        bw, bh = x2 - x1, y2 - y1
        if min(bw, bh) < min_side or max(bw, bh) / max(min(bw, bh), 1.0) > max_aspect:
            continue
        keep_idx.append(i)
        boxes.append([x1, y1, x2, y2])
    if not keep_idx:
        return [], torch.zeros((0, 4), device=masks_t.device)
    return keep_idx, torch.tensor(boxes, device=masks_t.device, dtype=torch.float32)


class OpenVocabDetector:
    """Wrapper supporting GroundingDINO-Base, MM-GroundingDINO-Large, and LLMDet-Large."""
    def __init__(self, key: str, labels: list[str], box_thr: float, device: str = "cuda"):
        from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
        self.key = key
        self.repo_id = PROPOSER_IDS[key]
        self.is_mm = key in ("mm_gdino_large", "llmdet_large")
        self.labels = labels
        self.prompt = " . ".join(labels) + " ."
        self.box_thr = box_thr
        self.device = device
        self.processor = AutoProcessor.from_pretrained(self.repo_id)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(self.repo_id).to(device).eval()

    @torch.inference_mode()
    def detect(self, img_pil: Image.Image, target_hw: tuple[int, int]):
        H, W = target_hw
        if self.is_mm:
            inputs = self.processor(images=img_pil, text=[self.labels], return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = self.model(**inputs)
            res = self.processor.post_process_grounded_object_detection(
                outputs, threshold=self.box_thr, target_sizes=[(H, W)]
            )[0]
        else:
            inputs = self.processor(images=img_pil, text=self.prompt, return_tensors="pt").to(self.device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = self.model(**inputs)
            res = self.processor.post_process_grounded_object_detection(
                outputs, inputs.input_ids, threshold=self.box_thr, text_threshold=self.box_thr, target_sizes=[(H, W)]
            )[0]
        return res["boxes"].float(), res["scores"].float()


class OpenVocabSam2Proposer:
    def __init__(
        self,
        proposer_key: str,
        sam_weights: str,
        labels: list[str],
        box_thr: float,
        tiled: bool = False,
        tile_frac: float = 0.58,
        box_nms_iou: float = 0.65,
        cache_dir: str = "",
        device: str = "cuda",
    ):
        from ultralytics import SAM
        self.device = device
        self.tiled = tiled
        self.tile_frac = tile_frac
        self.box_nms_iou = box_nms_iou
        self.detectors = []
        if proposer_key == "fusion_llmdet_gdino":
            self.detectors.append(OpenVocabDetector("llmdet_large", labels, box_thr, device))
            self.detectors.append(OpenVocabDetector("gdino_base", labels, box_thr, device))
        elif proposer_key == "fusion_mm_llmdet":
            self.detectors.append(OpenVocabDetector("mm_gdino_large", labels, box_thr, device))
            self.detectors.append(OpenVocabDetector("llmdet_large", labels, box_thr, device))
        else:
            self.detectors.append(OpenVocabDetector(proposer_key, labels, box_thr, device))

        if cache_dir:
            sam_path = Path(cache_dir) / sam_weights
            sam_path.parent.mkdir(parents=True, exist_ok=True)
            if not sam_path.exists():
                cwd = os.getcwd()
                os.chdir(str(sam_path.parent))
                self.sam = SAM(sam_weights)
                os.chdir(cwd)
            else:
                self.sam = SAM(str(sam_path))
        else:
            self.sam = SAM(resolve_sam_path(sam_weights))

    @torch.inference_mode()
    def _detect_boxes(self, img_rgb: np.ndarray, max_boxes: int):
        H, W = img_rgb.shape[:2]
        full_pil = Image.fromarray(img_rgb)
        all_b, all_s = [], []

        for det in self.detectors:
            b, s = det.detect(full_pil, (H, W))
            if len(b) > 0:
                all_b.append(b)
                all_s.append(s)

            if self.tiled:
                tw = int(round(W * self.tile_frac))
                th = int(round(H * self.tile_frac))
                tile_area = float(tw * th)
                coords = [(0, 0), (W - tw, 0), (0, H - th), (W - tw, H - th)]
                for x0, y0 in coords:
                    crop_pil = Image.fromarray(img_rgb[y0:y0 + th, x0:x0 + tw])
                    tb, ts = det.detect(crop_pil, (th, tw))
                    if len(tb) == 0:
                        continue
                    bw = (tb[:, 2] - tb[:, 0]).clamp_min(1.0)
                    bh = (tb[:, 3] - tb[:, 1]).clamp_min(1.0)
                    valid = (bw * bh) <= (0.45 * tile_area)
                    tb, ts = tb[valid], ts[valid]
                    if len(tb) == 0:
                        continue
                    tb[:, [0, 2]] += float(x0)
                    tb[:, [1, 3]] += float(y0)
                    tb[:, [0, 2]] = tb[:, [0, 2]].clamp(0.0, float(W))
                    tb[:, [1, 3]] = tb[:, [1, 3]].clamp(0.0, float(H))
                    all_b.append(tb)
                    all_s.append(ts)

        if not all_b:
            return torch.zeros((0, 4), device=self.device), torch.zeros((0,), device=self.device)
        boxes = torch.cat(all_b, dim=0)
        scores = torch.cat(all_s, dim=0)
        keep = nms(boxes, scores, iou_threshold=self.box_nms_iou)[:max_boxes]
        return boxes[keep], scores[keep]

    @torch.inference_mode()
    def propose(self, img_rgb: np.ndarray, max_boxes: int = 200):
        H, W = img_rgb.shape[:2]
        boxes, scores = self._detect_boxes(img_rgb, max_boxes=max_boxes)
        if len(boxes) == 0:
            return torch.zeros((0, H, W), dtype=torch.bool, device=self.device), torch.zeros((0, 4), device=self.device), torch.zeros((0,), device=self.device)

        b_np = boxes.cpu().numpy()
        masks_chunks = []
        for s in range(0, len(b_np), 64):
            e = min(s + 64, len(b_np))
            sam_res = self.sam(img_rgb, bboxes=b_np[s:e].tolist(), verbose=False, device=0)[0]
            if sam_res.masks is not None and len(sam_res.masks.data) > 0:
                m_c = sam_res.masks.data.to(self.device) > 0.5
                if m_c.shape[1:] != (H, W):
                    m_c = F.interpolate(m_c.float().unsqueeze(1), size=(H, W), mode="nearest").squeeze(1) > 0.5
                masks_chunks.append(m_c)
        if not masks_chunks:
            return torch.zeros((0, H, W), dtype=torch.bool, device=self.device), torch.zeros((0, 4), device=self.device), torch.zeros((0,), device=self.device)
        masks_t = torch.cat(masks_chunks, dim=0)
        n = min(masks_t.shape[0], scores.shape[0])
        return masks_t[:n], boxes[:n], scores[:n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["xyzibd", "itoddmv", "ipd"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--targets", required=True)
    parser.add_argument("--dino_model", default="vit_large_patch16_dinov3.lvd1689m")
    parser.add_argument("--dino_size", type=int, default=256)
    parser.add_argument("--dino_model_2", default="")
    parser.add_argument("--dino_size_2", type=int, default=224)
    parser.add_argument("--dino_w2", type=float, default=0.5)
    parser.add_argument("--n_subdiv", type=int, default=1)
    parser.add_argument("--n_inplane", type=int, default=4)
    parser.add_argument("--proposer", default="gdino_base", choices=["gdino_base", "mm_gdino_large", "llmdet_large", "fusion_llmdet_gdino", "fusion_mm_llmdet"])
    parser.add_argument("--box_thr", type=float, default=0.08)
    parser.add_argument("--tiled", action="store_true")
    parser.add_argument("--dark_rescue", action="store_true")
    parser.add_argument("--dark_rescue_match", action="store_true")
    parser.add_argument("--max_boxes", type=int, default=220)
    parser.add_argument("--sam_model", default="sam2.1_l.pt")
    parser.add_argument("--use_normals", action="store_true")
    parser.add_argument("--norm_weight", type=float, default=0.30)
    parser.add_argument("--use_geom3d", action="store_true")
    parser.add_argument("--use_plane_filter", action="store_true")
    parser.add_argument("--box_source", default="blend", choices=["mask", "gdino", "blend"])
    parser.add_argument("--same_nms_iou", type=float, default=0.50)
    parser.add_argument("--cross_nms_iou", type=float, default=0.72)
    parser.add_argument("--top_k_cls", type=int, default=1)
    parser.add_argument("--top_k_ratio", type=float, default=0.85)
    parser.add_argument("--score_thr", type=float, default=0.01)
    parser.add_argument("--max_dets", type=int, default=100)
    parser.add_argument("--tag", default="v4")
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--out_path", default="")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.use_normals:
        verify_normal_rotation_consistency()

    bop_root = get_bop_path()
    dataset_dir = bop_root / args.dataset
    dp_split = dataset_params.get_split_params(str(bop_root), args.dataset, args.split)
    default_sensor = dp_split["eval_sensor"]
    default_modality = dp_split["eval_modality"]

    out_dir = get_output_dir() / "results"
    cache_dir = Path(args.cache_dir) if args.cache_dir else get_cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Primary encoder + template bank
    enc1 = DinoEncoder(args.dino_model, img_size=args.dino_size, device="cuda")
    norm_tag = "_norm" if args.use_normals else ""
    cache_1 = cache_dir / f"{args.dataset}_v4_{args.dino_model.replace('/', '_')}_sz{args.dino_size}_sd{args.n_subdiv}_ip{args.n_inplane}{norm_tag}.pt"
    bank1 = onboard_dataset(dataset_dir, enc1, cache_1, n_subdiv=args.n_subdiv, n_inplane=args.n_inplane, bg_val=0, use_normals=args.use_normals)
    scorer1_rgb = TanimotoMuseScorer(bank1, key_prefix="", device="cuda")
    scorer1_norm = TanimotoMuseScorer(bank1, key_prefix="norm_", device="cuda") if args.use_normals else None

    # Optional secondary encoder for dual-backbone ensemble
    enc2, scorer2_rgb, scorer2_norm = None, None, None
    if args.dino_model_2:
        enc2 = DinoEncoder(args.dino_model_2, img_size=args.dino_size_2, device="cuda")
        cache_2 = cache_dir / f"{args.dataset}_v4_{args.dino_model_2.replace('/', '_')}_sz{args.dino_size_2}_sd{args.n_subdiv}_ip{args.n_inplane}{norm_tag}.pt"
        bank2 = onboard_dataset(dataset_dir, enc2, cache_2, n_subdiv=args.n_subdiv, n_inplane=args.n_inplane, bg_val=0, use_normals=args.use_normals)
        scorer2_rgb = TanimotoMuseScorer(bank2, key_prefix="", device="cuda")
        scorer2_norm = TanimotoMuseScorer(bank2, key_prefix="norm_", device="cuda") if args.use_normals else None

    proposer = OpenVocabSam2Proposer(
        proposer_key=args.proposer,
        sam_weights=args.sam_model,
        labels=DEFAULT_LABELS,
        box_thr=args.box_thr,
        tiled=args.tiled,
    )

    targets = load_bop_targets(dataset_dir / args.targets)
    if args.limit > 0:
        targets = targets[:args.limit]
    print(
        f"[RUN] {args.tag} | {args.dataset}/{args.split} ({len(targets)} imgs) | prop={args.proposer} thr={args.box_thr} tiled={args.tiled} "
        f"dark={args.dark_rescue} dino={args.dino_model}@{args.dino_size} d2={args.dino_model_2 or 'none'} "
        f"norm={args.use_normals}({args.norm_weight}) sd={args.n_subdiv} ip={args.n_inplane} box={args.box_source} "
        f"nms=({args.same_nms_iou},{args.cross_nms_iou}) topk={args.top_k_cls}",
        flush=True,
    )

    # Warmup
    dummy = np.full((720, 960, 3), 127, dtype=np.uint8)
    proposer.propose(dummy, max_boxes=10)
    torch.cuda.synchronize()

    cam_cache = {}
    all_results = []
    timings = []
    dark_hits = 0
    bs_enc1 = 32 if ("huge" in args.dino_model or "giant" in args.dino_model or args.dino_size >= 336) else 64
    bs_enc2 = 32 if args.dino_model_2 and ("huge" in args.dino_model_2 or "giant" in args.dino_model_2 or args.dino_size_2 >= 336) else 64

    for sid, im_id, t_sensor in tqdm(targets, desc=f"{args.tag}_{args.dataset}"):
        sensor = t_sensor or default_sensor
        modality = default_modality
        scene_dir = dataset_dir / args.split / f"{sid:06d}"
        im_path, depth_path, cam_path = resolve_image_paths(scene_dir, sensor, modality, im_id)
        if im_path is None:
            raise FileNotFoundError(f"Missing image for {args.dataset}/{args.split}/{sid:06d}/{im_id:06d}")

        ck = (sid, sensor)
        if ck not in cam_cache:
            cam_cache[ck] = inout.load_json(str(cam_path), keys_to_int=True)
        cam = cam_cache[ck][im_id]
        K = np.asarray(cam["cam_K"], dtype=np.float32).reshape(3, 3)
        f_mean = 0.5 * (float(K[0, 0]) + float(K[1, 1]))
        depth_scale = float(cam.get("depth_scale", 0.1))

        raw_im = cv2.imread(str(im_path), cv2.IMREAD_UNCHANGED)
        img_rgb = to_uint8_rgb(raw_im)

        depth_mm_t = None
        if depth_path is not None and (args.use_geom3d or args.use_plane_filter or args.use_normals):
            raw_d = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            depth_mm_t = torch.from_numpy(raw_d.astype(np.float32) * depth_scale).cuda()

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        img_prop = img_rgb
        was_dark = False
        if args.dark_rescue:
            img_prop, was_dark = lift_dark_image(img_rgb)
            if was_dark:
                dark_hits += 1

        masks_t, gboxes_t, confs_t = proposer.propose(img_prop, max_boxes=args.max_boxes)
        keep_idx, mboxes_t = tight_boxes_from_masks_gpu(masks_t)
        if not keep_idx:
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - t0)
            continue

        masks_t = masks_t[keep_idx]
        gboxes_t = gboxes_t[keep_idx]
        confs_t = confs_t[keep_idx]

        img_match_np = img_prop if (args.dark_rescue_match and was_dark) else img_rgb
        img_match_t = torch.from_numpy(img_match_np).cuda().permute(2, 0, 1).float() / 255.0

        # Optional 3D geometry stats + normal coverage
        est_L = est_W = est_zstd = z_cov = None
        if (args.use_geom3d or args.use_plane_filter or args.use_normals) and depth_mm_t is not None:
            est_L, est_W, est_zstd, z_cov = gpu_mask_geom_stats(masks_t, depth_mm_t, f_mean, ds=4)

        # Primary DINO RGB matching
        crops1_t, cmasks1_t = gpu_square_crops(img_match_t, masks_t, mboxes_t, out_size=args.dino_size, pad_ratio=1.15, bg_val=0.0)
        q1_rgb = enc1.encode_tensors(crops1_t, cmasks1_t, batch_size=bs_enc1)
        comb_rgb = scorer1_rgb.score_combined(q1_rgb)

        # Optional dual-backbone RGB
        if enc2 is not None:
            crops2_t, cmasks2_t = gpu_square_crops(img_match_t, masks_t, mboxes_t, out_size=args.dino_size_2, pad_ratio=1.15, bg_val=0.0)
            q2_rgb = enc2.encode_tensors(crops2_t, cmasks2_t, batch_size=bs_enc2)
            comb2_rgb = scorer2_rgb.score_combined(q2_rgb)
            comb_rgb = (1.0 - args.dino_w2) * comb_rgb + args.dino_w2 * comb2_rgb

        # Optional Surface-Normal dual-modality matching
        if args.use_normals and depth_mm_t is not None:
            n_rgb_t, n_val_t = depth_to_normal_rgb_gpu(depth_mm_t, float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]), is_real=True)
            nm_t = masks_t & n_val_t.unsqueeze(0)
            nc1_t, ncm1_t = gpu_square_crops(n_rgb_t, nm_t, mboxes_t, out_size=args.dino_size, pad_ratio=1.15, bg_val=0.0)
            q1_norm = enc1.encode_tensors(nc1_t, ncm1_t, batch_size=bs_enc1)
            comb_norm = scorer1_norm.score_combined(q1_norm)
            if enc2 is not None:
                nc2_t, ncm2_t = gpu_square_crops(n_rgb_t, nm_t, mboxes_t, out_size=args.dino_size_2, pad_ratio=1.15, bg_val=0.0)
                q2_norm = enc2.encode_tensors(nc2_t, ncm2_t, batch_size=bs_enc2)
                comb2_norm = scorer2_norm.score_combined(q2_norm)
                comb_norm = (1.0 - args.dino_w2) * comb_norm + args.dino_w2 * comb2_norm
            cov_t = torch.from_numpy(z_cov >= 0.25).to(comb_rgb.device)[:, None].float()
            w_eff = cov_t * args.norm_weight
            comb_final = (1.0 - w_eff) * comb_rgb + w_eff * comb_norm
        else:
            comb_final = comb_rgb

        scores_np, raw_comb_np = scorer1_rgb.finalize_scores(comb_final, confs_t)

        if args.use_geom3d and est_L is not None:
            scores_np = scores_np * geom3d_weights(est_L, est_W, scorer1_rgb.diams, scorer1_rgb.exts)
        if args.use_plane_filter and est_zstd is not None:
            is_flat = (est_zstd < 3.0) & (raw_comb_np.max(axis=1) < 0.45)
            scores_np[is_flat] *= 0.25

        # Expand top-k class candidates per proposal
        cand_prop, cand_cls, cand_scr = [], [], []
        n_prop = scores_np.shape[0]
        k_cls = min(max(args.top_k_cls, 1), scores_np.shape[1])
        top_idx = np.argsort(-scores_np, axis=1)[:, :k_cls]
        for i in range(n_prop):
            s_best = float(scores_np[i, top_idx[i, 0]])
            if s_best < args.score_thr:
                continue
            for r in range(k_cls):
                ci = int(top_idx[i, r])
                si = float(scores_np[i, ci])
                if si < args.score_thr:
                    continue
                if r > 0 and si < args.top_k_ratio * s_best:
                    continue
                cand_prop.append(i)
                cand_cls.append(ci)
                cand_scr.append(si)

        if not cand_prop:
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - t0)
            continue

        cand_prop = np.array(cand_prop, dtype=np.int64)
        cand_cls = np.array(cand_cls, dtype=np.int64)
        cand_scr = np.array(cand_scr, dtype=np.float32)

        nms_keep = gpu_mask_nms_class_aware(
            masks_t[cand_prop], cand_scr, cand_cls,
            same_iou=args.same_nms_iou, cross_iou=args.cross_nms_iou
        )
        nms_keep = nms_keep[:args.max_dets]

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        timings.append(dt)

        if args.box_source == "mask":
            out_boxes = mboxes_t.cpu().numpy()
        elif args.box_source == "gdino":
            out_boxes = gboxes_t.cpu().numpy()
        else:
            out_boxes = 0.5 * mboxes_t.cpu().numpy() + 0.5 * gboxes_t.cpu().numpy()

        sel_props = cand_prop[nms_keep]
        masks_final_np = masks_t[sel_props].cpu().numpy()
        for k, ci_idx in enumerate(nms_keep):
            pi = int(cand_prop[ci_idx])
            ci = int(cand_cls[ci_idx])
            x1, y1, x2, y2 = out_boxes[pi]
            all_results.append({
                "scene_id": int(sid),
                "image_id": int(im_id),
                "category_id": int(scorer1_rgb.obj_ids[ci]),
                "bbox": [float(x1), float(y1), float(max(x2 - x1, 1.0)), float(max(y2 - y1, 1.0))],
                "score": float(cand_scr[ci_idx]),
                "time": float(dt),
                "segmentation": mask_to_rle(masks_final_np[k]),
            })

    out_path = Path(args.out_path) if args.out_path else (out_dir / f"{args.tag}_{args.dataset}-{args.split}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inout.save_json(str(out_path), all_results)
    mean_t = float(np.mean(timings)) if timings else 0.0
    print(f"\n[DONE] {len(all_results)} dets / {len(timings)} imgs (dark_rescued={dark_hits}) -> {out_path}")
    print(f"[TIME] mean={mean_t:.3f}s/img | med={np.median(timings):.3f}s | p95={np.percentile(timings,95):.3f}s")


if __name__ == "__main__":
    main()
