#!/usr/bin/env python3
"""Build CAD-only DINOv3/DINOv2 multi-view RGB + Surface-Normal template bank."""
import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cadgeoh2.geometry_and_dino import DinoEncoder, onboard_dataset
from cadgeoh2.paths import get_bop_path, get_cache_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ipd", "xyzibd", "itoddmv"])
    ap.add_argument("--dino_model", default="vit_large_patch16_dinov3.lvd1689m")
    ap.add_argument("--dino_size", type=int, default=256)
    ap.add_argument("--n_subdiv", type=int, default=2)
    ap.add_argument("--n_inplane", type=int, default=4)
    ap.add_argument("--no_normals", action="store_true", help="Disable surface-normal template rendering")
    ap.add_argument("--cache_dir", default="")
    args = ap.parse_args()

    use_normals = not args.no_normals
    bop_root = get_bop_path()
    dataset_dir = bop_root / args.dataset
    cache_dir = Path(args.cache_dir) if args.cache_dir else get_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)

    norm_tag = "_norm" if use_normals else ""
    model_tag = args.dino_model.replace("/", "_")
    cache_path = cache_dir / f"{args.dataset}_v4_{model_tag}_sz{args.dino_size}_sd{args.n_subdiv}_ip{args.n_inplane}{norm_tag}.pt"

    t0 = time.perf_counter()
    enc = DinoEncoder(args.dino_model, img_size=args.dino_size, device="cuda")
    bank = onboard_dataset(
        dataset_dir=dataset_dir,
        encoder=enc,
        cache_path=cache_path,
        n_subdiv=args.n_subdiv,
        n_inplane=args.n_inplane,
        bg_val=0,
        use_normals=use_normals,
    )
    t_wall = time.perf_counter() - t0
    times = list(bank["onboard_time_s"].values())
    t_sum = float(sum(times))
    n_objs = max(len(times), 1)
    print(
        f"[TEMPLATE BANK READY] {args.dataset}: {cache_path} | "
        f"objs={len(times)} sum={t_sum:.2f}s ({t_sum / n_objs:.2f}s/obj) wall={t_wall:.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
