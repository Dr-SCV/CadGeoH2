#!/usr/bin/env python3
"""
Unified BOP-Industrial Track 11 Onboarding Driver (CadBinH2-v5):
  - Auto-builds DINOv3-L 648-view RGB+Normal template bank if missing
  - Runs DisjointNeg + HeightMapSettle dense 960x720 (4:3) bin piles + DA-RGBN (COCO format)
  - Trains H2-DETR-X @ exact 4:3 [736, 960], Mosaic([368, 480]), --no_photometric, num_workers=4
  - STRICTLY stop_epoch == epochs == 18, dummy_val = first 16 rendered train scenes, LAST.PTH ONLY
  - Asserts COMBINED (t_render_incl_disjoint + t_train + t_dino_sd2) / n_objs < 290.0s
"""
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = REPO_ROOT / "scripts"
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cadgeoh2.paths import get_cache_dir, get_h2_detr_dir

N_OBJS_MAP = {"ipd": 10, "xyzibd": 15, "itoddmv": 28}


def run(cmd, cwd=None):
    print(f"\n[CMD] {' '.join(map(str, cmd))}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, cwd=cwd, check=True)
    return time.perf_counter() - t0


def ensure_dino_bank_and_time(ds: str, cache_dir: Path) -> float:
    bank_p = cache_dir / f"{ds}_v4_vit_large_patch16_dinov3.lvd1689m_sz256_sd2_ip4_norm.pt"
    if not bank_p.exists():
        run([
            sys.executable, "-u", str(SCRIPTS / "onboard_dino_templates.py"),
            "--dataset", ds,
            "--dino_model", "vit_large_patch16_dinov3.lvd1689m",
            "--dino_size", "256",
            "--n_subdiv", "2",
            "--n_inplane", "4",
            "--cache_dir", str(cache_dir),
        ])
    bank = torch.load(bank_p, map_location="cpu", weights_only=False)
    return float(sum(bank["onboard_time_s"].values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True, choices=["ipd", "xyzibd", "itoddmv"])
    ap.add_argument("--img_h", type=int, default=736)
    ap.add_argument("--img_w", type=int, default=960)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--flat_epoch", type=int, default=10)
    ap.add_argument("--mosaic_epoch", type=int, default=13)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--h2_weights", default="weights/h2detr_x.pth")
    ap.add_argument("--cache_dir", default="")
    ap.add_argument("--onboard_root", default="")
    ap.add_argument("--runs_root", default="")
    ap.add_argument("--skip_render", action="store_true")
    args = ap.parse_args()

    h2_dir = get_h2_detr_dir()
    cache_dir = Path(args.cache_dir) if args.cache_dir else get_cache_dir()
    onboard_root = Path(args.onboard_root) if args.onboard_root else (REPO_ROOT / "onboard_data")
    runs_root = Path(args.runs_root) if args.runs_root else (REPO_ROOT / "runs")
    runs_root.mkdir(parents=True, exist_ok=True)
    out_json = runs_root / "onboard_v5_h2_timings.json"
    results = json.loads(out_json.read_text()) if out_json.exists() else {}

    for ds in args.datasets:
        n_objs = N_OBJS_MAP[ds]
        onboard_dir = onboard_root / ds
        run_dir = runs_root / f"{ds}_cad_binh2_v5"
        last_pth = run_dir / "last.pth"
        log_txt = run_dir / "log.txt"
        cfg_rel = f"configs/bop/h2detr_t11_v5_{ds}.yml"

        run([
            sys.executable, str(SCRIPTS / "make_h2detr_cfg.py"),
            "--dataset", ds,
            "--img_size", str(args.img_w),
            "--img_h", str(args.img_h),
            "--img_w", str(args.img_w),
            "--epochs", str(args.epochs),
            "--flat_epoch", str(args.flat_epoch),
            "--mosaic_epoch", str(args.mosaic_epoch),
            "--stop_epoch", str(args.epochs),
            "--num_workers", str(args.num_workers),
            "--no_photometric",
            "--data_root", str(onboard_dir),
            "--output_dir", str(run_dir),
            "--out_yml", str(h2_dir / cfg_rel),
        ])

        t_dino = ensure_dino_bank_and_time(ds, cache_dir)
        if not args.skip_render:
            t_render = run([
                sys.executable, "-u", str(SCRIPTS / "onboard_cad_render.py"),
                "--dataset", ds,
                "--format", "coco",
                "--num_scenes", "0",
                "--width", "960",
                "--height", "720",
                "--out_dir", str(onboard_dir),
                "--cache_dir", str(cache_dir),
                "--seed", "42",
            ])
        else:
            t_render = float(json.loads((onboard_dir / "render_v5_coco_meta.json").read_text())["t_render_total_sec"])

        t_train = run([
            "bash", "-lc",
            f"ulimit -n 65536 && '{sys.executable}' train.py -c '{cfg_rel}' -t '{args.h2_weights}' --use-amp --seed 42"
        ], cwd=str(h2_dir))

        assert last_pth.exists(), f"Missing {last_pth}!"
        lines = [ln for ln in log_txt.read_text().splitlines() if ln.strip()]
        first_rec = json.loads(lines[0])
        last_rec = json.loads(lines[-1])
        last_loss = float(last_rec["train_loss"])
        assert not math.isnan(last_loss), f"NaN train_loss on {ds}!"

        t_total = t_render + t_train + t_dino
        sec_per_obj = t_total / float(n_objs)
        meta = json.loads((onboard_dir / "render_v5_coco_meta.json").read_text())
        rec = {
            "dataset": ds, "n_objs": n_objs,
            "img_h": args.img_h, "img_w": args.img_w,
            "epochs": args.epochs, "num_workers": args.num_workers,
            "t_render_incl_disjoint_sec": round(t_render, 2),
            "t_train_sec": round(t_train, 2),
            "t_dino_sd2_sec": round(t_dino, 2),
            "t_total_sec": round(t_total, 2),
            "sec_per_obj_total": round(sec_per_obj, 2),
            "min_per_obj_total": round(sec_per_obj / 60.0, 3),
            "first_train_loss": round(float(first_rec["train_loss"]), 3),
            "last_train_loss": round(last_loss, 3),
            "last_epoch_logged": int(last_rec["epoch"]),
            "last_pth": str(last_pth),
            "budget_ok": sec_per_obj < 290.0,
            "render_meta": meta,
        }
        results[ds] = rec
        out_json.write_text(json.dumps(results, indent=2))
        print(
            f"[ONBOARD v5 H2 OK] {ds}: render={t_render:.1f}s + train={t_train:.1f}s + dino_sd2={t_dino:.1f}s = {t_total:.1f}s "
            f"({sec_per_obj:.1f}s/obj = {sec_per_obj / 60:.2f} min/obj < 4.83 min/obj) | "
            f"loss {first_rec['train_loss']:.2f} -> {last_loss:.2f}",
            flush=True,
        )
        assert sec_per_obj < 290.0, f"COMBINED BUDGET EXCEEDED on {ds}: {sec_per_obj:.1f}s/obj >= 290.0s/obj!"


if __name__ == "__main__":
    main()
