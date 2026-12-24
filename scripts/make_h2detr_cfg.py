#!/usr/bin/env python3
"""Generate unified zero-leakage Track 11 H2-DETR-X YAML configs."""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cadgeoh2.paths import get_h2_detr_dir

NUM_CLASSES = {"ipd": 10, "xyzibd": 15, "itoddmv": 28}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=list(NUM_CLASSES.keys()))
    p.add_argument("--img_size", type=int, default=960)
    p.add_argument("--img_h", type=int, default=736, help="Rectangular height (defaults to 736 for 4:3)")
    p.add_argument("--img_w", type=int, default=960, help="Rectangular width (defaults to 960 for 4:3)")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--flat_epoch", type=int, default=10)
    p.add_argument("--mosaic_epoch", type=int, default=13)
    p.add_argument("--stop_epoch", type=int, default=0, help="Defaults to epochs (NO val checkpoint reload)")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--data_root", default="")
    p.add_argument("--output_dir", default="")
    p.add_argument("--out_yml", default="")
    p.add_argument("--no_photometric", action="store_true", default=False, help="Omit RandomPhotometricDistort for DA-RGBN")
    args = p.parse_args()

    stop_ep = args.stop_epoch if args.stop_epoch > 0 else args.epochs
    assert stop_ep == args.epochs, "Track 11 strict compliance requires stop_epoch == epochs!"
    sz = args.img_size
    ih = args.img_h if args.img_h > 0 else sz
    iw = args.img_w if args.img_w > 0 else sz
    mos_sz = f"[{ih // 2}, {iw // 2}]" if (args.img_h > 0 or args.img_w > 0) else str(sz // 2)
    eval_sz_str = f"[{ih}, {iw}]"
    ds = args.dataset
    nc = NUM_CLASSES[ds]
    cfg_dir = get_h2_detr_dir() / "configs" / "bop"
    data_root = args.data_root or str(REPO_ROOT / "onboard_data" / ds)
    output_dir = args.output_dir or str(REPO_ROOT / "runs" / f"{ds}_cad_binh2_v5")
    out_yml = Path(args.out_yml) if args.out_yml else (cfg_dir / f"h2detr_t11_v5_{ds}.yml")
    out_yml.parent.mkdir(parents=True, exist_ok=True)

    photo_line = "" if args.no_photometric else "        - {type: RandomPhotometricDistort, p: 0.5}\n"
    yml = f"""__include__: [
  '../h2detr/h2detr_x.yml',
]

output_dir: {output_dir}

num_classes: {nc}
remap_mscoco_category: False

HierarchicalHybridViTAdapter:
  skip_load_backbone: True

epochs: {args.epochs}
warmup_iter: 200
flat_epoch: {args.flat_epoch}
checkpoint_freq: 20
print_freq: 50
sync_bn: False
use_amp: True
use_ema: True

ema:
  type: ModelEMA
  decay: 0.9995
  warmups: 500
  start: 0

eval_spatial_size: {eval_sz_str}

train_dataloader:
  dataset:
    img_folder: {data_root}/images/train
    ann_file: {data_root}/annotations/instances_train.json
    transforms:
      ops:
        - {{type: Mosaic, output_size: {mos_sz}, rotation_range: 0, translation_range: [0.1, 0.1], scaling_range: [0.5, 1.5],
           fill_value: 0, max_cached_images: 50, random_pop: True}}
{photo_line}        - {{type: RandomZoomOut, fill: 0}}
        - {{type: RandomIoUCrop, p: 0.8}}
        - {{type: SanitizeBoundingBoxes, min_size: 1}}
        - {{type: Resize, size: {eval_sz_str}}}
        - {{type: SanitizeBoundingBoxes, min_size: 1}}
        - {{type: ConvertPILImage, dtype: 'float32', scale: True}}
        - {{type: Normalize, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]}}
        - {{type: ConvertBoxes, fmt: 'cxcywh', normalize: True}}
      mosaic_epoch: {args.mosaic_epoch}
      mosaic_prob: 0.75
      stop_epoch: {stop_ep}
  collate_fn:
    mixup_prob: 0.5
    mixup_epoch: {args.mosaic_epoch}
  total_batch_size: {args.batch_size}
  num_workers: {args.num_workers}

val_dataloader:
  dataset:
    img_folder: {data_root}/images/train
    ann_file: {data_root}/annotations/instances_dummy_val.json
    transforms:
      ops:
        - {{type: Resize, size: {eval_sz_str}}}
        - {{type: ConvertPILImage, dtype: 'float32', scale: True}}
        - {{type: Normalize, mean: [0.485, 0.456, 0.406], std: [0.229, 0.224, 0.225]}}
      policy: default
  total_batch_size: 8
  num_workers: 2
"""
    out_yml.write_text(yml)
    print(f"[CFG] Wrote {out_yml} (ds={ds}, nc={nc}, sz={ih}x{iw}, ep={args.epochs}, flat={args.flat_epoch}, mos={args.mosaic_epoch}, stop={stop_ep})")


if __name__ == "__main__":
    main()
