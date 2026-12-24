#!/usr/bin/env python3
"""Multi-dataset BOP-Industrial val target builder, oracle checker, and COCO evaluator (xyzibd, itoddmv, ipd)."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = str(REPO_ROOT / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from cadgeoh2.paths import ensure_third_party_on_path, get_bop_path, get_bop_toolkit_dir, get_output_dir

ensure_third_party_on_path(need_h2=False, need_bop=True)
from bop_toolkit_lib import dataset_params, inout, pycoco_utils

BOP_PATH = get_bop_path()
TOOLKIT_SCRIPTS = get_bop_toolkit_dir() / "scripts"
RESULTS_DIR = get_output_dir() / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def prepare_val_targets(dataset: str):
    ds_dir = BOP_PATH / dataset
    dp_split = dataset_params.get_split_params(str(BOP_PATH), dataset, "val")
    sensor = dp_split["eval_sensor"]
    scene_ids = dp_split["scene_ids"]

    t_all = []
    t_sub = []
    for sid in scene_ids:
        gt_path = ds_dir / "val" / f"{sid:06d}" / f"scene_gt_{sensor}.json"
        gt = inout.load_json(str(gt_path), keys_to_int=True)
        im_ids = sorted(gt.keys())
        for im_id in im_ids:
            t_all.append({"scene_id": int(sid), "im_id": int(im_id)})
        # For xyzibd use 4/scene (60 imgs matching test); for itoddmv & ipd use all val imgs!
        if dataset == "xyzibd":
            for im_id in [0, 12, 25, 37]:
                if im_id in gt:
                    t_sub.append({"scene_id": int(sid), "im_id": int(im_id)})
        else:
            for im_id in im_ids:
                t_sub.append({"scene_id": int(sid), "im_id": int(im_id)})

    (ds_dir / "val_targets_bop24_all.json").write_text(json.dumps(t_all))
    default_name = "val_targets_bop24_4per.json" if dataset == "xyzibd" else "val_targets_bop24_all.json"
    if dataset == "xyzibd":
        (ds_dir / default_name).write_text(json.dumps(t_sub))
    print(f"[{dataset}] Wrote {default_name}: {len(t_sub)} imgs (total val={len(t_all)} imgs across {len(scene_ids)} scenes)")

    sample_scene = ds_dir / "val" / f"{scene_ids[0]:06d}"
    for bbox_type, check_name in [("modal", f"scene_gt_coco_modal_{sensor}.json"), ("amodal", f"scene_gt_coco_{sensor}.json")]:
        if (sample_scene / check_name).exists():
            print(f"[SKIP] {dataset}: {check_name} already exists.")
            continue
        print(f"[{dataset}] Generating {check_name} via calc_gt_coco.py ...", flush=True)
        cmd = [
            sys.executable,
            str(TOOLKIT_SCRIPTS / "calc_gt_coco.py"),
            "--dataset", dataset,
            "--dataset_split", "val",
            "--targets_filename", default_name,
            "--bbox_type", bbox_type,
            "--use_all_gt",
        ]
        subprocess.run(cmd, check=True)


def build_oracle_coco_results(dataset: str, targets_filename: str, bbox_type: str = "amodal") -> Path:
    ds_dir = BOP_PATH / dataset
    dp_split = dataset_params.get_split_params(str(BOP_PATH), dataset, "val")
    targets = inout.load_json(str(ds_dir / targets_filename))
    targets_by_scene = {}
    for t in targets:
        targets_by_scene.setdefault(int(t["scene_id"]), set()).add(int(t["im_id"]))

    results = []
    for sid, im_ids in sorted(targets_by_scene.items()):
        tpath_keys = dataset_params.scene_tpaths_keys(dp_split["eval_modality"], dp_split["eval_sensor"], sid)
        coco_path = dp_split[tpath_keys["scene_gt_coco_tpath"]].format(scene_id=sid)
        if bbox_type == "modal":
            coco_path = coco_path.replace("scene_gt_coco", "scene_gt_coco_modal")
        coco_ann = inout.load_json(coco_path, keys_to_int=True)
        for ann in coco_ann["annotations"]:
            if int(ann["image_id"]) in im_ids and not ann.get("iscrowd", 0):
                results.append({
                    "scene_id": int(sid),
                    "image_id": int(ann["image_id"]),
                    "category_id": int(ann["category_id"]),
                    "bbox": [float(x) for x in ann["bbox"]],
                    "score": 1.0,
                    "time": 0.001,
                    "segmentation": ann["segmentation"],
                })
    out_path = RESULTS_DIR / f"oracle_{dataset}-val_{bbox_type}.json"
    inout.save_json(str(out_path), results)
    print(f"[{dataset}] Wrote oracle results: {out_path} ({len(results)} instances)")
    return out_path


def evaluate_coco(results_path: Path, dataset: str, targets_filename: str, ann_type: str = "bbox", bbox_type: str = "amodal"):
    dp_split = dataset_params.get_split_params(str(BOP_PATH), dataset, "val")
    check_passed, check_msg = inout.check_coco_results(str(results_path), ann_type=ann_type)
    if not check_passed:
        raise ValueError(f"BOP COCO format check FAILED: {check_msg}")

    coco_results = inout.load_json(str(results_path), keys_to_int=True)
    targets = inout.load_json(str(Path(dp_split["base_path"]) / targets_filename))
    targets_org = {}
    for t in targets:
        targets_org.setdefault(int(t["scene_id"]), set()).add(int(t["im_id"]))

    results_org = {}
    for r in coco_results:
        if (ann_type == "bbox" and r.get("bbox")) or (ann_type == "segm" and r.get("segmentation")):
            results_org.setdefault(int(r["scene_id"]), []).append(r)

    dataset_coco_ann = None
    dataset_coco_results = None
    for i, sid in enumerate(sorted(targets_org.keys())):
        tpath_keys = dataset_params.scene_tpaths_keys(dp_split["eval_modality"], dp_split["eval_sensor"], sid)
        scene_coco_path = dp_split[tpath_keys["scene_gt_coco_tpath"]].format(scene_id=sid)
        if ann_type == "bbox" and bbox_type == "modal":
            scene_coco_path = scene_coco_path.replace("scene_gt_coco", "scene_gt_coco_modal")
        scene_ann = inout.load_json(scene_coco_path, keys_to_int=True)
        im_set = targets_org[sid]
        scene_ann["images"] = [img for img in scene_ann["images"] if int(img["id"]) in im_set]
        scene_ann["annotations"] = [ann for ann in scene_ann["annotations"] if int(ann["image_id"]) in im_set]
        scene_res = [r for r in results_org.get(sid, []) if int(r["image_id"]) in im_set]
        if i == 0:
            dataset_coco_ann = scene_ann
            dataset_coco_results = scene_res
        else:
            dataset_coco_ann, offset = pycoco_utils.merge_coco_annotations(dataset_coco_ann, scene_ann)
            dataset_coco_results = pycoco_utils.merge_coco_results(dataset_coco_results, scene_res, offset)

    cocoGt = COCO()
    cocoGt.dataset = dataset_coco_ann
    cocoGt.createIndex()
    if ann_type == "segm":
        pycoco_utils.ensure_rle_binary(dataset_coco_results, cocoGt)

    cocoDt = cocoGt.loadRes(dataset_coco_results)
    cocoEval = COCOeval(cocoGt, cocoDt, ann_type)
    cocoEval.params.imgIds = sorted(cocoGt.getImgIds())
    cocoEval.evaluate()
    cocoEval.accumulate()
    cocoEval.summarize()

    _, _, times, times_ok = inout.check_consistent_timings(coco_results, "image_id")
    mean_time = float(sum(times.values()) / len(times)) if times_ok and times else -1.0
    names = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large", "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
    scores = {k: float(v) for k, v in zip(names, cocoEval.stats)}
    scores["time_per_img_s"] = mean_time
    scores["num_preds"] = len(dataset_coco_results)
    scores["num_gt"] = len(dataset_coco_ann["annotations"])
    scores["num_imgs"] = len(dataset_coco_ann["images"])
    print(f"\n[SUMMARY] {results_path.name} ({ann_type}/{bbox_type}): AP={scores['AP']:.4f} AP50={scores['AP50']:.4f} AP75={scores['AP75']:.4f} AR100={scores['AR100']:.4f} time={mean_time:.3f}s/img preds={scores['num_preds']} gt={scores['num_gt']} imgs={scores['num_imgs']}")
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="xyzibd", choices=["xyzibd", "itoddmv", "ipd"])
    parser.add_argument("--targets", default="")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--results", type=str, default=None)
    parser.add_argument("--ann_type", default="bbox", choices=["bbox", "segm"])
    parser.add_argument("--bbox_type", default="amodal", choices=["modal", "amodal"])
    args = parser.parse_args()

    targets_name = args.targets or ("val_targets_bop24_4per.json" if args.dataset == "xyzibd" else "val_targets_bop24_all.json")
    if args.prepare:
        prepare_val_targets(args.dataset)
    if args.oracle:
        res_path = build_oracle_coco_results(args.dataset, targets_name, bbox_type=args.bbox_type)
        sb = evaluate_coco(res_path, args.dataset, targets_name, ann_type="bbox", bbox_type=args.bbox_type)
        ss = evaluate_coco(res_path, args.dataset, targets_name, ann_type="segm", bbox_type=args.bbox_type)
        assert sb["AP"] >= 0.99, f"{args.dataset} oracle bbox AP too low: {sb['AP']}"
        assert ss["AP"] >= 0.99, f"{args.dataset} oracle segm AP too low: {ss['AP']}"
        print(f"ORACLE SANITY CHECK PASSED FOR {args.dataset} (bbox & segm AP >= 0.99)!")
    if args.results:
        evaluate_coco(Path(args.results), args.dataset, targets_name, ann_type=args.ann_type, bbox_type=args.bbox_type)


if __name__ == "__main__":
    main()
