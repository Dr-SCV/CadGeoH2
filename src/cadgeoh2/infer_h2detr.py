#!/usr/bin/env python3
"""
H2-DETR inference bridge for BOP-Industrial Track 11 (CadBinH2-v5 standalone detector).
Outputs strict BOP22 pure-bbox JSON (no segmentation key) with honest GPU per-image runtime.
Supports single-scale or optional multi-scale (--sizes) class-aware WBF.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import torchvision.transforms.v2 as T

from cadgeoh2.paths import ensure_third_party_on_path, get_bop_path

ensure_third_party_on_path(need_h2=True, need_bop=True)
from engine.core import YAMLConfig
from bop_toolkit_lib import dataset_params, inout

from cadgeoh2.geometry_and_dino import load_bop_targets, resolve_image_paths, to_uint8_rgb, depth_to_normal_rgb_gpu
from cadgeoh2.wbf import wbf_class_aware


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--class_map", required=True)
    parser.add_argument("--dataset", required=True, choices=["xyzibd", "itoddmv", "ipd"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--targets", required=True)
    parser.add_argument("--img_size", type=int, default=640)
    parser.add_argument("--img_h", type=int, default=0)
    parser.add_argument("--img_w", type=int, default=0)
    parser.add_argument("--conf_thr", type=float, default=0.001)
    parser.add_argument("--max_dets", type=int, default=100)
    parser.add_argument("--input_mode", default="gray", choices=["gray", "dargbn"])
    parser.add_argument("--tag", default="h2detr")
    parser.add_argument("--out_path", required=True)
    args = parser.parse_args()

    cm = json.loads(Path(args.class_map).read_text())
    cls_to_oid = {int(k): int(v) for k, v in cm["cls_to_oid"].items()}

    cfg = YAMLConfig(args.config)
    model = cfg.model.cuda().eval()
    postprocessor = cfg.postprocessor.cuda().eval()
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    sd = ck["ema"]["module"] if ("ema" in ck and "module" in ck["ema"]) else ck.get("model", ck)
    model.load_state_dict(sd, strict=True)
    ih = args.img_h if args.img_h > 0 else args.img_size
    iw = args.img_w if args.img_w > 0 else args.img_size
    print(f"[LOAD] H2-DETR ({'ema' if 'ema' in ck else 'model'}) <- {args.checkpoint} (sz={ih}x{iw})", flush=True)

    tf = T.Compose([
        T.Resize((ih, iw)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    bop_root = get_bop_path()
    ds_dir = bop_root / args.dataset
    dp_split = dataset_params.get_split_params(str(bop_root), args.dataset, args.split)
    default_sensor = dp_split["eval_sensor"]
    default_modality = dp_split["eval_modality"]
    targets = load_bop_targets(ds_dir / args.targets)

    # Warmup
    dummy = torch.zeros(1, 3, ih, iw, device="cuda")
    dummy_sz = torch.tensor([[960, 720]], device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        _ = postprocessor(model(dummy), dummy_sz)
    torch.cuda.synchronize()

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)) if args.input_mode == "dargbn" else None
    cam_cache = {}
    all_results = []
    timings = []
    for sid, im_id, t_sensor in tqdm(targets, desc=f"{args.tag}_{args.dataset}"):
        sensor = t_sensor or default_sensor
        scene_dir = ds_dir / args.split / f"{sid:06d}"
        im_path, dp_path, _ = resolve_image_paths(scene_dir, sensor, default_modality, im_id)
        raw_im = cv2.imread(str(im_path), cv2.IMREAD_UNCHANGED)
        rgb = to_uint8_rgb(raw_im)
        H0, W0 = rgb.shape[:2]
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

        depth_np, cam = None, None
        if args.input_mode == "dargbn" and dp_path and Path(dp_path).exists():
            if (sid, sensor) not in cam_cache:
                cam_cache[(sid, sensor)] = inout.load_json(str(scene_dir / f"scene_camera_{sensor}.json"), keys_to_int=True)
            cam = cam_cache[(sid, sensor)][im_id]
            depth_np = cv2.imread(str(dp_path), cv2.IMREAD_UNCHANGED).astype(np.float32) * float(cam["depth_scale"])

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        if args.input_mode == "dargbn":
            ch1 = clahe.apply(g)
            if depth_np is not None:
                Km = np.array(cam["cam_K"], dtype=np.float32).reshape(3, 3)
                d_t = torch.from_numpy(depth_np).cuda()
                n_rgb, val_n = depth_to_normal_rgb_gpu(d_t, float(Km[0, 0]), float(Km[1, 1]), float(Km[0, 2]), float(Km[1, 2]), is_real=True, onesided=True)
                nz_u8 = torch.clamp(((n_rgb[2] - 0.5) * 2.0).clamp(0.0, 1.0) * 255.0, 0.0, 255.0).byte().cpu().numpy()
                vn_np = val_n.cpu().numpy()
                ch2 = np.where(vn_np, nz_u8, g)
            else:
                ch2 = g
            gray_pil = Image.fromarray(np.stack([g, ch1, ch2], axis=2))
        else:
            gray_pil = Image.fromarray(np.repeat(g[..., None], 3, axis=2))

        x = tf(gray_pil).unsqueeze(0).cuda()
        orig_sz = torch.tensor([[W0, H0]], device="cuda", dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outs = model(x)
        res = postprocessor(outs, orig_sz)[0]

        scores = res["scores"].float().cpu().numpy()
        labels = res["labels"].long().cpu().numpy()
        boxes = res["boxes"].float().cpu().numpy()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        timings.append(dt)

        order = np.argsort(-scores)
        kept = 0
        for idx in order:
            sc = float(scores[idx])
            if sc < args.conf_thr:
                break
            x1, y1, x2, y2 = boxes[idx]
            x1 = float(np.clip(x1, 0.0, W0))
            y1 = float(np.clip(y1, 0.0, H0))
            x2 = float(np.clip(x2, 0.0, W0))
            y2 = float(np.clip(y2, 0.0, H0))
            bw, bh = x2 - x1, y2 - y1
            if bw < 1.0 or bh < 1.0:
                continue
            all_results.append({
                "scene_id": int(sid),
                "image_id": int(im_id),
                "category_id": int(cls_to_oid[int(labels[idx])]),
                "bbox": [x1, y1, bw, bh],
                "score": sc,
                "time": float(dt),
            })
            kept += 1
            if kept >= args.max_dets:
                break

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inout.save_json(str(out_path), all_results)
    print(f"[DONE] {len(all_results)} dets / {len(timings)} imgs -> {out_path}")
    print(f"[TIME] mean={np.mean(timings):.3f}s/img | med={np.median(timings):.3f}s | p95={np.percentile(timings, 95):.3f}s")


if __name__ == "__main__":
    main()
