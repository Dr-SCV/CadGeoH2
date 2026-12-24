"""DisjointNeg primitive library, self-auditing filter, lighting, and procedural background utilities."""
import os
import time
from pathlib import Path

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import cv2
import numpy as np
import pyrender
import torch
import torch.nn.functional as F
import trimesh

from cadgeoh2.geometry_and_dino import DinoEncoder
from cadgeoh2.paths import get_cache_dir


def random_rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    u1, u2, u3 = rng.random(3)
    qx = np.sqrt(1.0 - u1) * np.sin(2.0 * np.pi * u2)
    qy = np.sqrt(1.0 - u1) * np.cos(2.0 * np.pi * u2)
    qz = np.sqrt(u1) * np.sin(2.0 * np.pi * u3)
    qw = np.sqrt(u1) * np.cos(2.0 * np.pi * u3)
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
    ], dtype=np.float32)


def front_hemisphere_light_rotation(rng: np.random.Generator, max_angle_deg: float = 68.0) -> np.ndarray:
    max_rad = np.deg2rad(max_angle_deg)
    cos_theta = float(rng.uniform(np.cos(max_rad), 1.0))
    sin_theta = float(np.sqrt(max(0.0, 1.0 - cos_theta * cos_theta)))
    phi = float(rng.uniform(0.0, 2.0 * np.pi))
    z_dir = np.array([-sin_theta * np.cos(phi), -sin_theta * np.sin(phi), cos_theta], dtype=np.float32)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(z_dir, up))) > 0.95:
        up = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_dir = np.cross(up, z_dir)
    x_dir /= max(float(np.linalg.norm(x_dir)), 1e-6)
    y_dir = np.cross(z_dir, x_dir)
    return np.stack([x_dir, y_dir, z_dir], axis=1).astype(np.float32)


def _normalize_unit_mesh(m: trimesh.Trimesh) -> trimesh.Trimesh:
    if not isinstance(m, trimesh.Trimesh):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    verts = np.asarray(m.vertices, dtype=np.float32)
    center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    verts = verts - center
    extent = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if extent > 1e-6:
        verts = verts / extent
    out = trimesh.Trimesh(vertices=verts, faces=np.asarray(m.faces, dtype=np.int64), process=False)
    _ = out.vertex_normals
    return out


def _make_l_bracket(t=0.14, h=0.7, w=0.55):
    b1 = trimesh.creation.box(extents=[w, t, h])
    b2 = trimesh.creation.box(extents=[w, h, t])
    b2.apply_translation([0.0, 0.5 * (h - t), -0.5 * (h - t)])
    return trimesh.util.concatenate([b1, b2])


def _make_u_channel(t=0.10, w=0.85, h=0.45, l=1.0):
    base = trimesh.creation.box(extents=[l, w, t])
    s1 = trimesh.creation.box(extents=[l, t, h]); s1.apply_translation([0.0, 0.5 * (w - t), 0.5 * (h - t)])
    s2 = trimesh.creation.box(extents=[l, t, h]); s2.apply_translation([0.0, -0.5 * (w - t), 0.5 * (h - t)])
    return trimesh.util.concatenate([base, s1, s2])


def _make_stepped_shaft(r1=0.35, h1=0.18, r2=0.15, h2=0.90):
    c1 = trimesh.creation.cylinder(radius=r1, height=h1, sections=16)
    c2 = trimesh.creation.cylinder(radius=r2, height=h2, sections=16)
    c2.apply_translation([0.0, 0.0, 0.5 * h2])
    return trimesh.util.concatenate([c1, c2])


def _make_jagged_polyhedron(seed: int):
    rng = np.random.default_rng(seed)
    m = trimesh.creation.icosphere(subdivisions=2, radius=0.45)
    v = np.asarray(m.vertices, dtype=np.float32)
    scale = rng.uniform(0.55, 1.45, size=(len(v), 1)).astype(np.float32)
    aniso = rng.uniform(0.5, 1.5, size=(1, 3)).astype(np.float32)
    return trimesh.Trimesh(vertices=v * scale * aniso, faces=m.faces, process=False)


def _make_bent_pipe(seed: int):
    segs = []
    p = np.zeros(3, dtype=np.float32)
    dirs = [np.array([1, 0, 0]), np.array([0, 1, 0]), np.array([0, 0, 1])]
    rng = np.random.default_rng(seed)
    for k in range(3):
        d = dirs[(k + seed) % 3].astype(np.float32)
        L = float(rng.uniform(0.35, 0.55))
        c = trimesh.creation.cylinder(radius=0.07, height=L, sections=12)
        if k % 3 == 0:
            R = trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0])
        elif k % 3 == 1:
            R = trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
        else:
            R = np.eye(4)
        c.apply_transform(R)
        c.apply_translation(p + 0.5 * L * d)
        p = p + L * d
        segs.append(c)
    return trimesh.util.concatenate(segs)


def _make_ribbed_bar():
    parts = [trimesh.creation.box(extents=[1.0, 0.14, 0.12])]
    for x in np.linspace(-0.42, 0.42, 6):
        r = trimesh.creation.box(extents=[0.06, 0.28, 0.20])
        r.apply_translation([float(x), 0.0, 0.0])
        parts.append(r)
    return trimesh.util.concatenate(parts)


def _make_manifold_cluster(seed: int):
    rng = np.random.default_rng(seed)
    parts = []
    for _ in range(5):
        ext = rng.uniform(0.15, 0.48, size=3)
        b = trimesh.creation.box(extents=ext)
        b.apply_translation(rng.uniform(-0.28, 0.28, size=3))
        parts.append(b)
    return trimesh.util.concatenate(parts)


def build_candidate_distractors() -> list[tuple[str, trimesh.Trimesh]]:
    bank = []

    def add(name, fn):
        try:
            bank.append((name, _normalize_unit_mesh(fn())))
        except Exception:
            pass

    # 26 classic industrial primitives
    for i, (r_min, r_max, h) in enumerate([(0.25, 0.45, 0.35), (0.35, 0.50, 0.15), (0.18, 0.36, 0.95), (0.40, 0.50, 0.55), (0.12, 0.42, 0.22)]):
        add(f"annulus_{i}", lambda a=r_min, b=r_max, c=h: trimesh.creation.annulus(r_min=a, r_max=b, height=c, sections=16))
    for i, (r, h) in enumerate([(0.06, 1.0), (0.12, 1.0), (0.28, 0.85), (0.50, 0.10), (0.45, 0.28)]):
        add(f"cyl_{i}", lambda a=r, b=h: trimesh.creation.cylinder(radius=a, height=b, sections=16))
    for i, ext in enumerate([(1.0, 0.25, 0.25), (1.0, 0.65, 0.08), (1.0, 0.45, 0.45), (0.75, 0.75, 0.16), (1.0, 0.12, 0.35), (0.85, 0.55, 0.30)]):
        add(f"box_{i}", lambda e=ext: trimesh.creation.box(extents=e))
    add("lbracket_0", lambda: _make_l_bracket(0.12, 0.75, 0.55))
    add("lbracket_1", lambda: _make_l_bracket(0.18, 0.60, 0.85))
    add("uchannel_0", lambda: _make_u_channel(0.08, 0.65, 0.40, 1.0))
    add("uchannel_1", lambda: _make_u_channel(0.12, 0.85, 0.30, 0.75))
    add("shaft_0", lambda: _make_stepped_shaft(0.38, 0.16, 0.15, 0.90))
    add("shaft_1", lambda: _make_stepped_shaft(0.42, 0.25, 0.20, 0.55))
    add("cone_0", lambda: trimesh.creation.cone(radius=0.35, height=0.80, sections=16))
    add("cone_1", lambda: trimesh.creation.cone(radius=0.45, height=0.35, sections=16))
    add("capsule_0", lambda: trimesh.creation.capsule(height=0.85, radius=0.14, count=[8, 8]))
    add("capsule_1", lambda: trimesh.creation.capsule(height=0.55, radius=0.24, count=[8, 8]))

    # 6 non-primitive irregular industrial clutter shapes (low collision with clean CADs!)
    add("jagged_0", lambda: _make_jagged_polyhedron(101))
    add("jagged_1", lambda: _make_jagged_polyhedron(202))
    add("bent_pipe_0", lambda: _make_bent_pipe(1))
    add("bent_pipe_1", lambda: _make_bent_pipe(2))
    add("ribbed_bar", _make_ribbed_bar)
    add("manifold_0", lambda: _make_manifold_cluster(7))
    return bank


def filter_disjoint_distractors(
    ds: str,
    candidates: list[tuple[str, trimesh.Trimesh]],
    sim_thr: float = 0.48,
    min_keep: int = 4,
    cache_dir: Path | None = None,
) -> tuple[list[trimesh.Trimesh], float, int]:
    """DisjointNeg: Self-audit candidate distractors vs target CAD DINOv3-L bank (CAD-ONLY!)."""
    t0 = time.perf_counter()
    c_dir = Path(cache_dir) if cache_dir is not None else get_cache_dir()
    bank_p = c_dir / f"{ds}_v4_vit_large_patch16_dinov3.lvd1689m_sz256_sd2_ip4_norm.pt"
    if not bank_p.exists():
        raise FileNotFoundError(
            f"Missing DINOv3-L template bank: {bank_p}. Run `python scripts/onboard_dino_templates.py --dataset {ds}` first."
        )
    bank = torch.load(bank_p, map_location="cpu", weights_only=False)
    obj_ids = bank["obj_ids"]
    tgt_cls = torch.cat([F.normalize(bank["cls"][o].float(), dim=-1) for o in obj_ids], dim=0).cuda()  # [C*V, D]

    enc = DinoEncoder("vit_large_patch16_dinov3.lvd1689m", img_size=256, device="cuda")
    ren = pyrender.OffscreenRenderer(256, 256)
    cam = pyrender.IntrinsicsCamera(fx=360.0, fy=360.0, cx=128.0, cy=128.0, znear=0.1, zfar=20.0)
    cv_to_gl = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)

    view_rots = [
        np.eye(3, dtype=np.float32),
        trimesh.transformations.rotation_matrix(np.deg2rad(55), [1, 0, 0])[:3, :3].astype(np.float32),
        trimesh.transformations.rotation_matrix(np.deg2rad(55), [0, 1, 0])[:3, :3].astype(np.float32),
        trimesh.transformations.rotation_matrix(np.deg2rad(120), [1, 1, 0])[:3, :3].astype(np.float32),
    ]
    mat = pyrender.MetallicRoughnessMaterial(baseColorFactor=[0.7, 0.7, 0.7, 1.0], metallicFactor=0.5, roughnessFactor=0.4, doubleSided=True)

    crops, masks = [], []
    for _, mesh in candidates:
        pm = pyrender.Mesh.from_trimesh(mesh, material=mat, smooth=False)
        for R in view_rots:
            sc = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.3, 0.3, 0.3])
            sc.add(cam, pose=np.eye(4))
            l = pyrender.DirectionalLight(color=np.ones(3), intensity=4.0)
            sc.add(l, pose=np.eye(4))
            T_cv = np.eye(4, dtype=np.float32)
            T_cv[:3, :3] = R
            T_cv[:3, 3] = [0.0, 0.0, 2.2]
            sc.add(pm, pose=cv_to_gl @ T_cv)
            col, dep = ren.render(sc)
            crops.append(col[:, :, :3].copy())
            masks.append((dep > 0.0).astype(np.float32))
    ren.delete()

    c_t = torch.from_numpy(np.stack(crops)).cuda().permute(0, 3, 1, 2).float() / 255.0
    m_t = torch.from_numpy(np.stack(masks)).cuda().unsqueeze(1)
    q = enc.encode_tensors(c_t, m_t, batch_size=64)
    q_cls = F.normalize(q["cls"].float(), dim=-1)  # [N*4, D]
    sims = (q_cls @ tgt_cls.T).amax(dim=-1).reshape(len(candidates), len(view_rots)).amax(dim=-1).cpu().numpy()

    del enc, tgt_cls, c_t, m_t, q, q_cls
    torch.cuda.empty_cache()

    kept_idx = [i for i, s in enumerate(sims) if s <= sim_thr]
    if len(kept_idx) < min_keep:
        kept_idx = np.argsort(sims)[:min_keep].tolist()
    pruned = [(candidates[i][0], round(float(sims[i]), 3)) for i in range(len(candidates)) if i not in kept_idx]
    kept_names = [(candidates[i][0], round(float(sims[i]), 3)) for i in kept_idx]
    dt = time.perf_counter() - t0
    print(f"[DisjointNeg] {ds}: kept {len(kept_idx)}/{len(candidates)} distractors (thr={sim_thr}) in {dt:.2f}s", flush=True)
    print(f"  pruned ({len(pruned)}): {pruned[:10]}", flush=True)
    print(f"  kept_top5_sim: {sorted(kept_names, key=lambda x: -x[1])[:5]}", flush=True)
    return [candidates[i][1] for i in kept_idx], dt, len(kept_idx)


def scale_mesh_vertices(m: trimesh.Trimesh, scale: float) -> trimesh.Trimesh:
    return trimesh.Trimesh(vertices=np.asarray(m.vertices, dtype=np.float32) * float(scale), faces=m.faces, process=False)


def make_procedural_gray_bg(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    mode = rng.random()
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if mode < 0.22:
        base = float(rng.uniform(16.0, 150.0))
        gx = float(rng.uniform(-42.0, 42.0))
        gy = float(rng.uniform(-42.0, 42.0))
        bg = base + gx * (xx / max(w - 1, 1) - 0.5) + gy * (yy / max(h - 1, 1) - 0.5)
        bg += rng.normal(0.0, float(rng.uniform(1.5, 6.0)), size=(h, w)).astype(np.float32)
        return np.clip(bg, 0.0, 255.0).astype(np.uint8)
    elif mode < 0.42:
        base = float(rng.uniform(8.0, 62.0))
        bg = np.full((h, w), base, dtype=np.float32)
        cy, cx = float(rng.uniform(0.3, 0.7)) * h, float(rng.uniform(0.3, 0.7)) * w
        d2 = ((yy - cy) / h) ** 2 + ((xx - cx) / w) ** 2
        bg *= np.clip(1.2 - float(rng.uniform(0.5, 1.3)) * d2, 0.22, 1.3)
        bg_u8 = np.clip(bg + rng.normal(0.0, float(rng.uniform(1.0, 5.0)), size=(h, w)), 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.65:
            for _ in range(int(rng.integers(4, 18))):
                p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                col = int(np.clip(base + rng.uniform(-25.0, 40.0), 0, 255))
                cv2.line(bg_u8, p1, p2, col, int(rng.integers(1, 3)))
        return bg_u8
    elif mode < 0.62:
        base = float(rng.uniform(12.0, 125.0))
        bg_u8 = np.clip(np.full((h, w), base, dtype=np.float32) + rng.normal(0.0, 4.0, (h, w)), 0.0, 255.0).astype(np.uint8)
        for _ in range(int(rng.integers(6, 24))):
            col = int(rng.uniform(4, 215))
            t = rng.random()
            if t < 0.5:
                x1, y1 = int(rng.integers(-40, w)), int(rng.integers(-40, h))
                x2, y2 = x1 + int(rng.integers(15, w // 3)), y1 + int(rng.integers(15, h // 3))
                cv2.rectangle(bg_u8, (x1, y1), (x2, y2), col, -1)
            elif t < 0.8:
                cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
                r = int(rng.integers(8, min(w, h) // 6))
                cv2.circle(bg_u8, (cx, cy), r, col, -1)
            else:
                p1 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                p2 = (int(rng.integers(0, w)), int(rng.integers(0, h)))
                cv2.line(bg_u8, p1, p2, col, int(rng.integers(4, 24)))
        if rng.random() < 0.5:
            bg_u8 = cv2.GaussianBlur(bg_u8, (5, 5), 0)
        return bg_u8
    elif mode < 0.80:
        inner = float(rng.uniform(10.0, 110.0))
        rim = float(np.clip(inner + rng.choice([-1.0, 1.0]) * rng.uniform(25.0, 90.0), 4.0, 225.0))
        bg = np.full((h, w), inner, dtype=np.float32)
        bg += float(rng.uniform(-25.0, 25.0)) * (yy / max(h - 1, 1) - 0.5)
        n_edges = int(rng.integers(1, 5))
        for edge in rng.choice(["top", "bottom", "left", "right"], size=n_edges, replace=False):
            thick = int(rng.integers(max(12, min(h, w) // 20), max(24, min(h, w) // 5)))
            bevel = max(4, thick // 4)
            step_col = float(np.clip(0.5 * (inner + rim) + rng.uniform(-15.0, 15.0), 0.0, 255.0))
            if edge == "top":
                bg[:thick, :] = rim; bg[thick:thick + bevel, :] = step_col
            elif edge == "bottom":
                bg[h - thick:, :] = rim; bg[max(0, h - thick - bevel):h - thick, :] = step_col
            elif edge == "left":
                bg[:, :thick] = rim; bg[:, thick:thick + bevel] = step_col
            else:
                bg[:, w - thick:] = rim; bg[:, max(0, w - thick - bevel):w - thick] = step_col
        bg += rng.normal(0.0, float(rng.uniform(1.5, 6.0)), size=(h, w)).astype(np.float32)
        return np.clip(bg, 0.0, 255.0).astype(np.uint8)
    else:
        base = float(rng.uniform(16.0, 128.0))
        streak_noise = rng.normal(0.0, float(rng.uniform(18.0, 48.0)), size=(h, w)).astype(np.float32)
        streaks = cv2.GaussianBlur(streak_noise, (25, 1) if (rng.random() < 0.5) else (1, 25), 0)
        gx = float(rng.uniform(-35.0, 35.0))
        gy = float(rng.uniform(-35.0, 35.0))
        bg = base + streaks + gx * (xx / max(w - 1, 1) - 0.5) + gy * (yy / max(h - 1, 1) - 0.5)
        bg_u8 = np.clip(bg, 0.0, 255.0).astype(np.uint8)
        if rng.random() < 0.55:
            step = int(rng.integers(32, 92))
            rad = int(rng.integers(max(2, step // 14), max(4, step // 6)))
            ox, oy = int(rng.integers(0, step)), int(rng.integers(0, step))
            hole_col = int(np.clip(base * rng.uniform(0.15, 0.50), 0, 255))
            for y0 in range(oy, h, step):
                for x0 in range(ox, w, step):
                    cv2.circle(bg_u8, (x0, y0), rad, hole_col, -1)
        return bg_u8


def shift_mask_zero_wrap(mask_f: np.ndarray, dx: int, dy: int) -> np.ndarray:
    shifted = np.roll(np.roll(mask_f, dy, axis=0), dx, axis=1)
    if dy > 0: shifted[:dy, :] = 0.0
    elif dy < 0: shifted[dy:, :] = 0.0
    if dx > 0: shifted[:, :dx] = 0.0
    elif dx < 0: shifted[:, dx:] = 0.0
    return shifted
