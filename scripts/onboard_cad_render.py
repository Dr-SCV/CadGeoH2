#!/usr/bin/env python3
"""
Stage 5 (PhysBin-CadGeo v5) CAD-ONLY Renderer:
  1. DisjointNeg     — Reused self-auditing DINOv3-L CAD-disjoint distractor pruning (100% CAD-only).
  2. HeightMapSettle — Exact 2.5D Z-heightmap lowest-potential-energy gravity settling (<2ms/scene,
                       zero PyBullet!) generating dense 14-38 object single/multi-SKU bin piles
                       inside recessed 3D metallic bin walls (Regime A, 60%), mixed with sparse/coplanar
                       multi-SKU tray scenes (Regime B, 40%) at aspect-preserving 960x720 (4:3).
  3. DA-RGBN (raw)   — Encodes BGR=[Ch0=valid_Nz_12_255_or_0, Ch1=CLAHE, Ch2=Gray] at JPEG q=94 so
                       AugDARgbnV5 randomizes exposure, CLAHE, and depth-hole fallbacks every epoch.

STRICT ZERO-LEAKAGE GUARANTEE:
  - Reads ONLY datasets/<ds>/models/obj_*.ply, models_info.json, and CAD-only DINOv3 template bank.
  - NEVER reads train_pbr, val, or test images/cameras during rendering!
  - dummy_val = first 16 non-empty rendered train scenes ONLY.
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import torch
import trimesh
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cadgeoh2.cad_render_utils import (
    build_candidate_distractors,
    filter_disjoint_distractors,
    front_hemisphere_light_rotation,
    make_procedural_gray_bg,
    random_rotation_matrix,
    scale_mesh_vertices,
    shift_mask_zero_wrap,
)
from cadgeoh2.geometry_and_dino import depth_to_normal_rgb_gpu
from cadgeoh2.paths import get_bop_path, get_cache_dir

BOP_ROOT = get_bop_path()


def add_3d_bin_walls(scene, unit_beam, half_w: float, half_h: float, z_floor0: float, d_ref: float, rng: np.random.Generator, cv_to_gl: np.ndarray, all_four: bool = True):
    wall_h = float(rng.uniform(0.65, 2.2)) * d_ref
    thick = float(rng.uniform(0.06, 0.16)) * max(2.0 * half_w, 2.0 * half_h)
    z_w = z_floor0 - 0.45 * wall_h
    vw = float(rng.uniform(0.08, 0.80))
    mat_w = pyrender.MetallicRoughnessMaterial(
        baseColorFactor=[vw, vw, vw, 1.0],
        metallicFactor=float(rng.uniform(0.15, 0.95)),
        roughnessFactor=float(rng.uniform(0.20, 0.85)),
        doubleSided=True,
    )
    edges = ["top", "bottom", "left", "right"] if all_four else list(rng.choice(["top", "bottom", "left", "right"], size=int(rng.integers(2, 5)), replace=False))
    for edge in edges:
        if edge in ("top", "bottom"):
            ext = np.array([2.0 * half_w + 2.0 * thick, thick, wall_h], dtype=np.float32)
            pos = np.array([0.0, (-1.0 if edge == "top" else 1.0) * (half_h + 0.5 * thick), z_w], dtype=np.float32)
        else:
            ext = np.array([thick, 2.0 * half_h + 2.0 * thick, wall_h], dtype=np.float32)
            pos = np.array([(-1.0 if edge == "left" else 1.0) * (half_w + 0.5 * thick), 0.0, z_w], dtype=np.float32)
        wm = trimesh.Trimesh(vertices=np.asarray(unit_beam.vertices, dtype=np.float32) * ext, faces=unit_beam.faces, process=False)
        T_w = np.eye(4, dtype=np.float32)
        T_w[:3, 3] = pos
        scene.add(pyrender.Mesh.from_trimesh(wm, material=mat_w, smooth=False), pose=cv_to_gl @ T_w)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=["xyzibd", "itoddmv", "ipd"])
    parser.add_argument("--num_scenes", type=int, default=0, help="0 = auto min(4800, max(2400, 240 * n_objs))")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--sim_thr", type=float, default=0.48)
    parser.add_argument("--format", default="coco", choices=["yolo", "coco"])
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--cache_dir", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t_start = time.perf_counter()
    ds_dir = BOP_ROOT / args.dataset
    out_dir = Path(args.out_dir) if args.out_dir else (REPO_ROOT / "onboard_data" / args.dataset)
    img_tr = out_dir / "images" / "train"
    lbl_tr = out_dir / "labels" / "train"
    img_dv = out_dir / "images" / "dummy_val"
    lbl_dv = out_dir / "labels" / "dummy_val"
    ann_dir = out_dir / "annotations"
    if args.format == "coco":
        for d in (img_tr, ann_dir):
            d.mkdir(parents=True, exist_ok=True)
    else:
        for d in (img_tr, lbl_tr, img_dv, lbl_dv):
            d.mkdir(parents=True, exist_ok=True)

    # STRICTLY read ONLY models_info.json + models/obj_*.ply + CAD-only DINOv3 bank!
    models_info = json.loads((ds_dir / "models" / "models_info.json").read_text())
    obj_ids = sorted(int(k) for k in models_info.keys())
    oid_to_cls = {oid: i for i, oid in enumerate(obj_ids)}
    cls_to_oid = {i: oid for i, oid in enumerate(obj_ids)}
    (out_dir / "class_map.json").write_text(json.dumps({"obj_ids": obj_ids, "oid_to_cls": oid_to_cls, "cls_to_oid": cls_to_oid}, indent=2))

    num_scenes = int(args.num_scenes) if args.num_scenes > 0 else min(4800, max(2400, 240 * len(obj_ids)))
    rng = np.random.default_rng(args.seed)
    diams = {oid: float(models_info[str(oid)]["diameter"]) for oid in obj_ids}
    d_med = float(np.median(list(diams.values())))

    # Step A: DisjointNeg self-auditing distractor filtering (CAD-only!)
    candidates = build_candidate_distractors()
    distractor_bank, t_disjoint, n_kept_neg = filter_disjoint_distractors(args.dataset, candidates, sim_thr=args.sim_thr, min_keep=4, cache_dir=(Path(args.cache_dir) if args.cache_dir else get_cache_dir()))

    # Step B: Load CAD meshes once & sample 500 surface vertices
    base_tm, pts_3d = {}, {}
    for oid in obj_ids:
        ply = ds_dir / "models" / f"obj_{oid:06d}.ply"
        m = trimesh.load(str(ply), force="mesh", process=False)
        if not isinstance(m, trimesh.Trimesh):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        _ = m.vertex_normals
        base_tm[oid] = m
        verts = np.asarray(m.vertices, dtype=np.float32)
        pts_3d[oid] = verts[rng.choice(len(verts), size=500, replace=False)] if len(verts) > 500 else verts

    unit_beam = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    W, H = int(args.width), int(args.height)
    fx = fy = 1.45 * float(W)
    cx = float(W) * 0.5
    cy = float(H) * 0.5
    cam = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=10.0, zfar=25000.0)
    cam_pose_gl = np.eye(4, dtype=np.float32)
    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    renderer = pyrender.OffscreenRenderer(W, H)

    # Analytical pixel offset grid for ultra-fast tilted 3D floor depth synthesis
    yy_g, xx_g = np.mgrid[0:H, 0:W].astype(np.float32)
    ux_g = (xx_g - cx) / fx
    uy_g = (yy_g - cy) / fy

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    erode_k3 = np.ones((3, 3), dtype=np.uint8)
    GH, GW = 96, 128

    cls_counts = np.zeros(len(obj_ids), dtype=np.int64)
    reg_a_counts, reg_b_counts = [], []
    valid_n_fracs = []
    saved_names = []
    images_coco, anns_coco = [], []
    ann_id = 1
    zero_dep_scenes = 0
    t_settle_sum = 0.0
    total_boxes = 0

    for idx in tqdm(range(num_scenes), desc=f"render_v5_{args.dataset}"):
        amb = float(rng.uniform(0.05, 0.42))
        scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[amb, amb, amb])
        scene.add(cam, pose=cam_pose_gl)

        key_light = pyrender.DirectionalLight(color=np.ones(3), intensity=float(rng.uniform(2.0, 8.5)))
        lp0 = np.eye(4, dtype=np.float32)
        lp0[:3, :3] = front_hemisphere_light_rotation(rng, max_angle_deg=68.0)
        scene.add(key_light, pose=lp0)
        for _ in range(int(rng.integers(0, 3))):
            light = pyrender.DirectionalLight(color=np.ones(3), intensity=float(rng.uniform(0.8, 4.0)))
            lp = np.eye(4, dtype=np.float32)
            lp[:3, :3] = random_rotation_matrix(rng)
            scene.add(light, pose=lp)

        is_regime_a = rng.random() < 0.60
        placements = []

        if is_regime_a:
            # Regime A (60%): Dense Gravity-Settled Bin Pile via exact 2.5D HeightMapSettle!
            K = int(rng.integers(14, 39))
            if rng.random() < 0.75:
                n_sku = 1
            else:
                n_sku = int(rng.integers(2, min(4, len(obj_ids)) + 1))
            pool = rng.choice(obj_ids, size=n_sku, replace=False)
            chosen_oids = rng.choice(pool, size=K, replace=True)

            d_ref = float(np.median([diams[int(o)] for o in chosen_oids]))
            target_frac = float(np.exp(rng.uniform(np.log(0.042), np.log(0.24))))
            Z_base = d_ref * fx / (float(W) * target_frac)
            z_floor0 = Z_base * float(rng.uniform(1.10, 1.24))
            half_w = float(rng.uniform(0.32, 0.48)) * (z_floor0 * float(W) / fx)
            half_h = float(rng.uniform(0.32, 0.48)) * (z_floor0 * float(H) / fy)
            has_floor = True

            ts0 = time.perf_counter()
            z_map = np.full((GH, GW), z_floor0, dtype=np.float32)
            dx_g = (2.0 * half_w) / float(GW)
            dy_g = (2.0 * half_h) / float(GH)

            for oid in chosen_oids:
                oid = int(oid)
                R_i = random_rotation_matrix(rng)
                V = pts_3d[oid] @ R_i.T  # [500, 3]
                best_z = -1e9
                best_xy = None
                best_gx = best_gy = None

                for _ in range(6):
                    x_c = float(rng.uniform(-0.92 * half_w, 0.92 * half_w))
                    y_c = float(rng.uniform(-0.92 * half_h, 0.92 * half_h))
                    gx = np.clip(((V[:, 0] + x_c + half_w) / dx_g).astype(np.int32), 0, GW - 1)
                    gy = np.clip(((V[:, 1] + y_c + half_h) / dy_g).astype(np.int32), 0, GH - 1)
                    # Tightest non-interpenetrating resting Z (camera looks down +Z; floor is largest Z)
                    z_c = float(np.min(z_map[gy, gx] - V[:, 2]))
                    if z_c > best_z:
                        best_z = z_c
                        best_xy = (x_c, y_c)
                        best_gx, best_gy = gx, gy

                if best_xy is None or best_z < 0.52 * Z_base:
                    continue

                z_c = best_z + float(rng.uniform(-0.02, 0.04)) * 0.5 * diams[oid]
                np.minimum.at(z_map, (best_gy, best_gx), z_c + V[:, 2])
                y0 = max(0, int(best_gy.min()) - 1)
                y1 = min(GH, int(best_gy.max()) + 2)
                x0 = max(0, int(best_gx.min()) - 1)
                x1 = min(GW, int(best_gx.max()) + 2)
                if (y1 - y0) >= 3 and (x1 - x0) >= 3:
                    z_map[y0:y1, x0:x1] = cv2.erode(z_map[y0:y1, x0:x1], erode_k3, borderType=cv2.BORDER_REPLICATE)

                v = float(rng.uniform(0.07, 0.95))
                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[v, v, v, 1.0],
                    metallicFactor=float(rng.uniform(0.05, 0.96)),
                    roughnessFactor=float(rng.uniform(0.12, 0.88)),
                    doubleSided=True,
                )
                pm = pyrender.Mesh.from_trimesh(base_tm[oid], material=mat, smooth=True)
                T_cv = np.eye(4, dtype=np.float32)
                T_cv[:3, :3] = R_i
                T_cv[:3, 3] = [best_xy[0], best_xy[1], z_c]
                scene.add(pm, pose=cv_to_gl @ T_cv)
                placements.append((oid, T_cv))
            t_settle_sum += (time.perf_counter() - ts0)

            # Recessed 3D metallic bin walls (p=0.75)
            if rng.random() < 0.75:
                add_3d_bin_walls(scene, unit_beam, half_w, half_h, z_floor0, d_ref, rng, cv_to_gl, all_four=True)

            # Optional 0..4 DisjointNeg distractors (p=0.50)
            if rng.random() < 0.50:
                n_neg = int(rng.integers(0, 5))
                for _ in range(n_neg):
                    dm = distractor_bank[int(rng.integers(0, len(distractor_bank)))]
                    s_neg = float(rng.uniform(0.40, 1.85)) * d_ref
                    dm_sc = scale_mesh_vertices(dm, s_neg)
                    vn = float(rng.uniform(0.06, 0.95))
                    mat_n = pyrender.MetallicRoughnessMaterial(
                        baseColorFactor=[vn, vn, vn, 1.0],
                        metallicFactor=float(rng.uniform(0.05, 0.98)),
                        roughnessFactor=float(rng.uniform(0.10, 0.90)),
                        doubleSided=True,
                    )
                    z_n = float(rng.uniform(0.75 * Z_base, z_floor0))
                    x_n = float(rng.uniform(-0.92 * half_w, 0.92 * half_w))
                    y_n = float(rng.uniform(-0.92 * half_h, 0.92 * half_h))
                    T_n = np.eye(4, dtype=np.float32)
                    T_n[:3, :3] = random_rotation_matrix(rng)
                    T_n[:3, 3] = [x_n, y_n, z_n]
                    scene.add(pyrender.Mesh.from_trimesh(dm_sc, material=mat_n, smooth=False), pose=cv_to_gl @ T_n)
        else:
            # Regime B (40%): Sparse/Coplanar Multi-SKU Tray & Inspection Surface (matches v4 strength!)
            K = int(rng.integers(3, 19))
            if rng.random() < 0.30:
                n_sku = int(rng.integers(1, min(4, len(obj_ids) + 1)))
                pool = rng.choice(obj_ids, size=n_sku, replace=False)
                chosen_oids = rng.choice(pool, size=K, replace=True)
            else:
                chosen_oids = rng.choice(obj_ids, size=K, replace=True)

            d_ref = d_med if (rng.random() < 0.50) else float(np.median([diams[int(o)] for o in chosen_oids]))
            target_frac = float(np.exp(rng.uniform(np.log(0.038), np.log(0.42))))
            Z_base = d_ref * fx / (float(W) * target_frac)
            spread = 0.30 if (rng.random() < 0.50) else 0.46
            has_floor = rng.random() < 0.75
            coplanar = rng.random() < 0.45
            z_floor0 = Z_base * float(rng.uniform(1.08, 1.24))

            placed_centers, placed_radii = [], []
            for oid in chosen_oids:
                oid = int(oid)
                r_i = 0.5 * diams[oid]
                best_pos, best_pen = None, 1e9
                for _ in range(12):
                    if coplanar:
                        z_i = z_floor0 - r_i * float(rng.uniform(0.65, 1.10))
                    else:
                        layer = float(rng.choice([0.0, 0.45, 0.90], p=[0.45, 0.35, 0.20]))
                        z_i = z_floor0 - r_i * float(rng.uniform(0.60, 1.05)) - layer * d_ref
                    z_i = max(z_i, 0.45 * Z_base)
                    x_i = float(rng.uniform(-spread, spread)) * (z_i * float(W) / fx)
                    y_i = float(rng.uniform(-spread, spread)) * (z_i * float(H) / fy)
                    cand = np.array([x_i, y_i, z_i], dtype=np.float32)
                    if not placed_centers:
                        best_pos = cand
                        break
                    min_clear = min(float(np.linalg.norm(cand - pc)) - 0.72 * (r_i + pr) for pc, pr in zip(placed_centers, placed_radii))
                    if min_clear >= 0.0:
                        best_pos = cand
                        break
                    if -min_clear < best_pen:
                        best_pen = -min_clear
                        best_pos = cand
                placed_centers.append(best_pos)
                placed_radii.append(r_i)

                v = float(rng.uniform(0.07, 0.95))
                mat = pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[v, v, v, 1.0],
                    metallicFactor=float(rng.uniform(0.05, 0.96)),
                    roughnessFactor=float(rng.uniform(0.12, 0.88)),
                    doubleSided=True,
                )
                T_cv = np.eye(4, dtype=np.float32)
                T_cv[:3, :3] = random_rotation_matrix(rng)
                T_cv[:3, 3] = best_pos
                scene.add(pyrender.Mesh.from_trimesh(base_tm[oid], material=mat, smooth=True), pose=cv_to_gl @ T_cv)
                placements.append((oid, T_cv))

            if rng.random() < 0.75:
                n_neg = int(rng.integers(2, 9))
                for _ in range(n_neg):
                    dm = distractor_bank[int(rng.integers(0, len(distractor_bank)))]
                    s_neg = float(rng.uniform(0.35, 2.10)) * d_ref
                    dm_sc = scale_mesh_vertices(dm, s_neg)
                    vn = float(rng.uniform(0.06, 0.95))
                    mat_n = pyrender.MetallicRoughnessMaterial(
                        baseColorFactor=[vn, vn, vn, 1.0],
                        metallicFactor=float(rng.uniform(0.05, 0.98)),
                        roughnessFactor=float(rng.uniform(0.10, 0.90)),
                        doubleSided=True,
                    )
                    z_n = Z_base * (float(rng.uniform(0.90, 1.14)) if coplanar else float(rng.uniform(0.68, 1.40)))
                    x_n = float(rng.uniform(-0.52, 0.52)) * (z_n * float(W) / fx)
                    y_n = float(rng.uniform(-0.52, 0.52)) * (z_n * float(H) / fy)
                    T_n = np.eye(4, dtype=np.float32)
                    T_n[:3, :3] = random_rotation_matrix(rng)
                    T_n[:3, 3] = [x_n, y_n, z_n]
                    scene.add(pyrender.Mesh.from_trimesh(dm_sc, material=mat_n, smooth=False), pose=cv_to_gl @ T_n)

            if rng.random() < 0.35:
                hw = 0.52 * (Z_base * float(W) / fx)
                hh = 0.52 * (Z_base * float(H) / fy)
                add_3d_bin_walls(scene, unit_beam, hw, hh, z_floor0, d_ref, rng, cv_to_gl, all_four=False)

        color, depth_obj = renderer.render(scene)
        fg_gray = cv2.cvtColor(color[:, :, :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
        fg_mask = (depth_obj > 0.0).astype(np.float32)

        # Rich 5-mode procedural background + soft contact shadow
        bg_gray = make_procedural_gray_bg(H, W, rng).astype(np.float32)
        dx_s, dy_s = int(rng.integers(-14, 15)), int(rng.integers(-14, 15))
        shadow_blur = cv2.GaussianBlur(shift_mask_zero_wrap(fg_mask, dx_s, dy_s), (0, 0), sigmaX=float(rng.uniform(4.0, 14.0)))
        bg_gray = bg_gray * (1.0 - float(rng.uniform(0.20, 0.65)) * shadow_blur)
        alpha = cv2.GaussianBlur(fg_mask, (3, 3), 0.6) if (rng.random() < 0.50) else fg_mask
        comp = alpha * fg_gray + (1.0 - alpha) * bg_gray
        if rng.random() < 0.25:
            comp = cv2.GaussianBlur(comp, (3, 3), float(rng.uniform(0.35, 0.90)))
        if args.format == "coco":
            # Proven v4 DA-RGBN exposure/contrast/gamma + dark-bin simulation (matches --no_photometric H2-DETR!)
            m_c = float(comp.mean())
            mult = float(np.exp(rng.uniform(np.log(0.42), np.log(1.65))))
            contrast = float(rng.uniform(0.70, 1.65))
            comp = ((comp - m_c) * contrast + m_c) * mult + float(rng.uniform(-10.0, 10.0))
            if rng.random() < 0.25:
                comp *= float(rng.uniform(0.30, 0.65))
            if rng.random() < 0.55:
                gamma = float(rng.uniform(0.60, 1.60))
                comp = np.power(np.clip(comp / 255.0, 1e-6, 1.0), gamma) * 255.0
            if rng.random() < 0.50:
                comp += rng.normal(0.0, float(rng.uniform(1.0, 6.0)), size=(H, W)).astype(np.float32)
            cur_mean = float(np.clip(comp, 0.0, 255.0).mean())
            if cur_mean < 14.0:
                comp = comp + (14.0 - cur_mean)
        comp_u8 = np.clip(comp, 0.0, 255.0).astype(np.uint8)
        ch1_u8 = clahe.apply(comp_u8)

        # Analytical tilted 3D floor + object depth -> onesided Nz
        if args.format == "coco" and rng.random() < 0.25:
            zero_dep_scenes += 1
            ch2_u8 = comp_u8
            valid_n_fracs.append(0.0)
        else:
            if has_floor:
                tx = float(np.tan(np.deg2rad(rng.uniform(-12.0, 12.0))))
                ty = float(np.tan(np.deg2rad(rng.uniform(-12.0, 12.0))))
                z_floor = np.maximum(z_floor0 + tx * ux_g * z_floor0 + ty * uy_g * z_floor0, 50.0)
                depth_scene = np.where(depth_obj > 0.0, np.minimum(depth_obj, z_floor), z_floor).astype(np.float32)
            else:
                depth_scene = depth_obj.astype(np.float32)
            sigma = float(rng.uniform(0.0, 0.20))
            if sigma > 0.0:
                valid_d = depth_scene > 0.0
                depth_scene = np.where(valid_d, np.maximum(depth_scene + rng.normal(0.0, sigma, size=(H, W)).astype(np.float32), 0.0), 0.0)

            d_t = torch.from_numpy(depth_scene).cuda()
            n_rgb, val_n = depth_to_normal_rgb_gpu(d_t, fx, fy, cx, cy, is_real=True, onesided=True)
            nz = ((n_rgb[2] - 0.5) * 2.0).clamp(0.0, 1.0).cpu().numpy()
            if args.format == "coco":
                vn_np = val_n.cpu().numpy() & (nz >= float(rng.uniform(0.08, 0.30)))
                drop_frac = float(rng.uniform(0.05, 0.72))
                if drop_frac > 0.0:
                    gh_d, gw_d = max(H // 16, 4), max(W // 16, 4)
                    coarse = (rng.random((gh_d, gw_d)) < (0.7 * drop_frac)).astype(np.uint8)
                    coarse_up = cv2.resize(coarse, (W, H), interpolation=cv2.INTER_NEAREST) > 0
                    fine = rng.random((H, W)) < (0.4 * drop_frac)
                    vn_np &= ~(coarse_up | fine)
                nz_u8 = np.clip(nz * 255.0, 0.0, 255.0).astype(np.uint8)
                ch2_u8 = np.where(vn_np, nz_u8, comp_u8)
            else:
                vn_np = val_n.cpu().numpy() & (nz >= 0.08)
                ch2_u8 = np.where(vn_np, np.clip(nz * 243.0 + 12.0, 12.0, 255.0).astype(np.uint8), 0)
            valid_n_fracs.append(float(vn_np.mean()))

        # Compute exact amodal 2D bbox + Z-buffer visibility ONLY for target objects
        yolo_lines = []
        scene_anns = []
        for oid, T_cv in placements:
            P = pts_3d[oid] @ T_cv[:3, :3].T + T_cv[:3, 3]
            zp = P[:, 2]
            if np.any(zp <= 20.0):
                zp_v = zp[zp > 20.0]
                if len(zp_v) < 20:
                    continue
                P = P[zp > 20.0]
                zp = zp_v
            u = fx * P[:, 0] / zp + cx
            v = fy * P[:, 1] / zp + cy
            x1 = max(0.0, min(float(W), float(u.min())))
            y1 = max(0.0, min(float(H), float(v.min())))
            x2 = max(0.0, min(float(W), float(u.max())))
            y2 = max(0.0, min(float(H), float(v.max())))
            bw, bh = x2 - x1, y2 - y1
            if bw < 6.0 or bh < 6.0:
                continue
            in_b = (u >= 0.0) & (u < float(W) - 0.5) & (v >= 0.0) & (v < float(H) - 0.5)
            if not np.any(in_b):
                continue
            up = np.clip(np.round(u[in_b]).astype(np.int32), 0, W - 1)
            vp = np.clip(np.round(v[in_b]).astype(np.int32), 0, H - 1)
            d_at = depth_obj[vp, up]
            tol = 0.04 * diams[oid]
            visib = float(np.mean((d_at > 0.0) & (zp[in_b] <= d_at + tol)))
            if visib < 0.10:
                continue
            c_idx = oid_to_cls[oid]
            if args.format == "coco":
                scene_anns.append({
                    "id": ann_id,
                    "image_id": idx + 1,
                    "category_id": c_idx,
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                })
                ann_id += 1
            else:
                xc = np.clip((x1 + 0.5 * bw) / float(W), 0.0, 1.0)
                yc = np.clip((y1 + 0.5 * bh) / float(H), 0.0, 1.0)
                wn = np.clip(bw / float(W), 0.0, 1.0)
                hn = np.clip(bh / float(H), 0.0, 1.0)
                yolo_lines.append(f"{c_idx} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
            cls_counts[c_idx] += 1

        n_cur = len(scene_anns) if args.format == "coco" else len(yolo_lines)
        if n_cur == 0:
            continue

        stem = f"{idx:06d}"
        # Save BGR=[Ch2, Ch1, Ch0] so PIL/RGB loads [Gray, CLAHE, Nz_or_Gray]!
        bgr_out = cv2.merge([ch2_u8, ch1_u8, comp_u8])
        cv2.imwrite(str(img_tr / f"{stem}.jpg"), bgr_out, [cv2.IMWRITE_JPEG_QUALITY, 94])
        if args.format == "coco":
            images_coco.append({"id": idx + 1, "file_name": f"{stem}.jpg", "width": W, "height": H})
            anns_coco.extend(scene_anns)
        else:
            (lbl_tr / f"{stem}.txt").write_text("\n".join(yolo_lines) + "\n")
        saved_names.append(stem)
        total_boxes += n_cur
        if is_regime_a:
            reg_a_counts.append(n_cur)
        else:
            reg_b_counts.append(n_cur)

    renderer.delete()

    if args.format == "coco":
        cats_coco = [{"id": i, "name": f"obj_{oid:06d}"} for i, oid in enumerate(obj_ids)]
        (ann_dir / "instances_train.json").write_text(json.dumps({"images": images_coco, "annotations": anns_coco, "categories": cats_coco}))
        dummy_imgs = images_coco[:16]
        dummy_ids = {im["id"] for im in dummy_imgs}
        dummy_anns = [a for a in anns_coco if a["image_id"] in dummy_ids]
        (ann_dir / "instances_dummy_val.json").write_text(json.dumps({"images": dummy_imgs, "annotations": dummy_anns, "categories": cats_coco}))
        dv_count = len(dummy_imgs)
    else:
        dv_stems = saved_names[:16]
        for st in dv_stems:
            shutil.copy2(img_tr / f"{st}.jpg", img_dv / f"{st}.jpg")
            shutil.copy2(lbl_tr / f"{st}.txt", lbl_dv / f"{st}.txt")
        names_yaml = "\n".join(f"  {i}: obj_{oid:06d}" for i, oid in enumerate(obj_ids))
        (out_dir / "data.yaml").write_text(
            f"path: {out_dir}\n"
            f"train: images/train\n"
            f"val: images/dummy_val\n"
            f"nc: {len(obj_ids)}\n"
            f"names:\n{names_yaml}\n"
        )
        dv_count = len(dv_stems)

    t_render = time.perf_counter() - t_start
    meta = {
        "dataset": args.dataset,
        "format": args.format,
        "n_objs": len(obj_ids),
        "width": W,
        "height": H,
        "num_scenes": len(saved_names),
        "num_dummy_val": dv_count,
        "n_kept_neg": n_kept_neg,
        "n_total_neg_candidates": len(candidates),
        "regime_a_scenes": len(reg_a_counts),
        "regime_a_mean_boxes": round(float(np.mean(reg_a_counts)), 2) if reg_a_counts else 0.0,
        "regime_b_scenes": len(reg_b_counts),
        "regime_b_mean_boxes": round(float(np.mean(reg_b_counts)), 2) if reg_b_counts else 0.0,
        "total_boxes": total_boxes,
        "min_cls_boxes": int(cls_counts.min()),
        "max_cls_boxes": int(cls_counts.max()),
        "valid_n_frac_mean": round(float(np.mean(valid_n_fracs)), 3) if valid_n_fracs else 0.0,
        "zero_dep_scenes": zero_dep_scenes,
        "t_disjoint_sec": round(t_disjoint, 2),
        "t_settle_total_sec": round(t_settle_sum, 2),
        "ms_per_scene_settle": round(1000.0 * t_settle_sum / max(len(reg_a_counts), 1), 2),
        "t_render_total_sec": round(t_render, 2),
        "sec_per_scene": round(t_render / max(len(saved_names), 1), 4),
    }
    meta_name = "render_v5_coco_meta.json" if args.format == "coco" else "render_v5_meta.json"
    (out_dir / meta_name).write_text(json.dumps(meta, indent=2))
    print(
        f"[DONE] {args.dataset} CAD-ONLY v5 (DisjointNeg+HeightMapSettle+DA-RGBN): {meta['num_scenes']}/{num_scenes} scenes @ {W}x{H} | "
        f"RegA={meta['regime_a_scenes']} ({meta['regime_a_mean_boxes']:.1f} box/im, {meta['ms_per_scene_settle']:.2f}ms settle) | "
        f"RegB={meta['regime_b_scenes']} ({meta['regime_b_mean_boxes']:.1f} box/im) | "
        f"total={total_boxes} (min={meta['min_cls_boxes']}, max={meta['max_cls_boxes']}) | "
        f"valid_n={meta['valid_n_frac_mean']*100:.1f}% | t={t_render:.1f}s ({meta['sec_per_scene']:.3f}s/sc, {t_render/len(obj_ids):.2f}s/obj)",
        flush=True,
    )


if __name__ == "__main__":
    main()
