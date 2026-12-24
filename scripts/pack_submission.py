#!/usr/bin/env python3
"""Strip 'segmentation' key for pure-bbox BOP uploads, validate strictly with bop_toolkit, check coverage & timing."""
import argparse
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cadgeoh2.paths import ensure_third_party_on_path, get_bop_path

ensure_third_party_on_path(need_h2=False, need_bop=True)
from bop_toolkit_lib import inout

from cadgeoh2.geometry_and_dino import load_bop_targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--dataset", required=True, choices=["xyzibd", "itoddmv", "ipd"])
    parser.add_argument("--targets", default="test_targets_bop24.json")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    raw = inout.load_json(str(src))
    cleaned = []
    times_by_im = defaultdict(set)
    for d in raw:
        c = {
            "scene_id": int(d["scene_id"]),
            "image_id": int(d["image_id"]),
            "category_id": int(d["category_id"]),
            "bbox": [float(v) for v in d["bbox"]],
            "score": float(d["score"]),
            "time": float(d["time"]),
        }
        cleaned.append(c)
        times_by_im[(c["scene_id"], c["image_id"])].add(round(c["time"], 6))

    # Sanity check time consistency per image
    inconsistent = [k for k, v in times_by_im.items() if len(v) > 1]
    assert not inconsistent, f"Inconsistent per-image times: {inconsistent[:5]}"

    # Coverage check
    bop_root = get_bop_path()
    tgts = load_bop_targets(bop_root / args.dataset / args.targets)
    tgt_keys = {(s, i) for s, i, _ in tgts}
    cov = len(set(times_by_im.keys()) & tgt_keys)
    mean_t = sum(next(iter(v)) for v in times_by_im.values()) / max(len(times_by_im), 1)

    inout.save_json(str(dst), cleaned)
    ok = inout.check_coco_results(str(dst), ann_type="bbox", enforce_no_segm_if_bbox=True)
    if not ok:
        raise RuntimeError(f"bop_toolkit check_coco_results FAILED for {dst}!")
    mb = dst.stat().st_size / (1024 * 1024)
    print(f"[PACK OK] {dst.name} ({mb:.2f} MB) | dets={len(cleaned)} | imgs_with_dets={cov}/{len(tgt_keys)} | mean_t={mean_t:.3f}s")


if __name__ == "__main__":
    main()
