"""
Honest-timing class-aware Weighted Boxes Fusion (WBF) for BOP-Industrial Track 11
hybrid ensembles (e.g., CadGeoH2-SingleAcc-v5 and CadGeoH2-MVMax-v5).

Outputs strict BOP22 pure-bbox JSON (no segmentation key).
Every image's reported 'time' equals the sum of all input streams' per-image times
(falling back to each stream's dataset mean time if a stream emitted 0 boxes for that image)
plus measured WBF runtime dt_wbf.
"""
import argparse
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from cadgeoh2.paths import ensure_third_party_on_path

ensure_third_party_on_path(need_h2=False, need_bop=True)
from bop_toolkit_lib import inout


def wbf_class_aware(boxes_list, scores_list, labels_list, weights, iou_thr=0.60, conf_thr=0.001, max_dets=100):
    all_items = []
    sum_w = sum(weights)
    for m_idx, (bs, ss, ls, w) in enumerate(zip(boxes_list, scores_list, labels_list, weights)):
        if w <= 0 or len(bs) == 0:
            continue
        for b, s, c in zip(bs, ss, ls):
            if s < conf_thr:
                continue
            all_items.append((int(c), float(s * w), float(s), m_idx, b.astype(np.float64)))
    if not all_items:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)

    by_cls = {}
    for it in all_items:
        by_cls.setdefault(it[0], []).append(it)

    out_b, out_s, out_c = [], [], []
    for c, items in by_cls.items():
        items.sort(key=lambda x: -x[1])
        clusters = []
        for _, ws, _, m_idx, box in items:
            best_k, best_iou = -1, iou_thr
            for k, cl in enumerate(clusters):
                fb = cl[3]
                ix1 = max(box[0], fb[0])
                iy1 = max(box[1], fb[1])
                ix2 = min(box[2], fb[2])
                iy2 = min(box[3], fb[3])
                iw = max(0.0, ix2 - ix1)
                ih = max(0.0, iy2 - iy1)
                inter = iw * ih
                if inter <= 0.0:
                    continue
                area_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
                area_b = max(0.0, fb[2] - fb[0]) * max(0.0, fb[3] - fb[1])
                iou = inter / max(area_a + area_b - inter, 1e-9)
                if iou > best_iou:
                    best_iou = iou
                    best_k = k
            if best_k >= 0:
                cl = clusters[best_k]
                cl[0] += box * ws
                cl[1] += ws
                cl[2] += 1
                cl[3] = cl[0] / max(cl[1], 1e-9)
                cl[4].add(m_idx)
            else:
                clusters.append([box * ws, ws, 1, box.copy(), {m_idx}])
        for cl in clusters:
            fused_s = min(1.0, cl[1] / max(sum_w, 1e-9))
            out_b.append(cl[3])
            out_s.append(fused_s)
            out_c.append(c)

    order = np.argsort(-np.array(out_s))[:max_dets]
    return np.array(out_b, np.float32)[order], np.array(out_s, np.float32)[order], np.array(out_c, np.int64)[order]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="List of BOP detection JSON paths")
    parser.add_argument("--weights", nargs="+", type=float, required=True, help="Matching WBF weights")
    parser.add_argument("--wbf_iou", type=float, default=0.68)
    parser.add_argument("--conf_thr", type=float, default=0.001)
    parser.add_argument("--max_dets", type=int, default=100)
    parser.add_argument("--out_path", required=True)
    args = parser.parse_args()

    assert len(args.inputs) == len(args.weights), "--inputs and --weights length mismatch"
    n_in = len(args.inputs)

    groups = []
    im_times = []
    mean_times = []
    all_keys = set()
    for p_str in args.inputs:
        data = inout.load_json(str(p_str))
        g = defaultdict(list)
        t_map = {}
        for d in data:
            k = (int(d["scene_id"]), int(d["image_id"]))
            t_val = float(d["time"])
            if k in t_map:
                assert abs(t_map[k] - t_val) < 1e-4, f"Inconsistent time in {p_str} at {k}: {t_map[k]} vs {t_val}"
            else:
                t_map[k] = t_val
            g[k].append(d)
        groups.append(g)
        im_times.append(t_map)
        mean_times.append(float(np.mean(list(t_map.values()))) if t_map else 0.0)
        all_keys.update(g.keys())

    sorted_keys = sorted(all_keys)
    out = []
    tot_times = []
    for key in sorted_keys:
        sid, imid = key
        bl, sl, cl, wl = [], [], [], []
        for g, w in zip(groups, args.weights):
            if w <= 0.0:
                continue
            its = g.get(key, [])
            if its:
                bs = np.array(
                    [[float(d["bbox"][0]), float(d["bbox"][1]), float(d["bbox"][0]) + float(d["bbox"][2]), float(d["bbox"][1]) + float(d["bbox"][3])] for d in its],
                    dtype=np.float32,
                )
                ss = np.array([float(d["score"]) for d in its], dtype=np.float32)
                cs = np.array([int(d["category_id"]) for d in its], dtype=np.int64)
                bl.append(bs)
                sl.append(ss)
                cl.append(cs)
                wl.append(w)

        t0 = time.perf_counter()
        if bl:
            fb, fs, fc = wbf_class_aware(bl, sl, cl, wl, iou_thr=args.wbf_iou, conf_thr=args.conf_thr, max_dets=args.max_dets)
        else:
            fb, fs, fc = np.zeros((0, 4), np.float32), np.zeros((0,), np.float32), np.zeros((0,), np.int64)
        dt_wbf = time.perf_counter() - t0

        t_total = sum(im_times[k].get(key, mean_times[k]) for k in range(n_in)) + dt_wbf
        tot_times.append(t_total)

        for b, s, c in zip(fb, fs, fc):
            x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            out.append({
                "scene_id": int(sid),
                "image_id": int(imid),
                "category_id": int(c),
                "bbox": [x1, y1, max(x2 - x1, 1.0), max(y2 - y1, 1.0)],
                "score": float(s),
                "time": float(t_total),
            })

    out_path = Path(args.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    inout.save_json(str(out_path), out)
    in_str = ", ".join(f"{t:.3f}s" for t in mean_times)
    print(f"[FUSED] dets={len(out)} imgs={len(sorted_keys)} mean_t={np.mean(tot_times):.3f}s (inputs_mean=[{in_str}]) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
