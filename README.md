# CadGeoH2: Physics-Settled CAD-Only 3D Geometric Unseen Object Detection

**CadGeoH2** is a CAD-only, physics-settled 2D unseen object detection framework built for industrial bin picking on **BOP-Industrial Track 11** (`detection-unseen-bop23/bop-industrial`: `IPD`, `XYZ-IBD`, `ITODD-MV`).

It combines fast, self-audited 2.5D gravity-settled synthetic onboarding (`< 5 min/object` on a single RTX A6000, **0% `train_pbr`**, **0% `val` checkpoint selection**, **`last.pth` only**) with 3D geometric surface-normal verification, scene-adaptive background-cell contrastive suppression, and optional calibrated multi-view 3D lifting.

---

## Live BOP-Industrial Track 11 Leaderboard Results

Official hidden-test results (`task=5`). Ranks are among methods with results on **all three** datasets, taken from the [BOP-Industrial Track 11 Leaderboard](https://bop.felk.cvut.cz/leaderboards/detection-unseen-bop23/bop-industrial/) snapshot of **2026-12-24**. The leaderboard is live and ranks may change, so check the link for the current standings.

| Rank | Method | Test Image | `AP_Industrial` | `IPD` | `XYZ-IBD` | `ITODD-MV` | Time (s/img) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| #1 | `Metric6D (RGB, Multi-View)` | RGB | 0.854 | 0.930 | 0.900 | 0.734 | 32.574 |
| #2 | `3PTv2` | RGB | 0.707 | 0.745 | 0.826 | 0.549 | 1.433 |
| **#3** | **`CadGeoH2-MVMax-v5` (ours)** | RGB-D | **0.607** | 0.626 | 0.616 | 0.580 | 4.942 |
| **#4** | **`CadGeoH2-SingleAcc-v5` (ours)** | RGB-D | **0.602** | 0.615 | 0.615 | 0.577 | 3.288 |
| **#5** | **`CadGeoH2-v5` (ours)** | RGB-D | **0.584** | 0.595 | 0.611 | 0.547 | **0.710** |
| #6 | `3PT-Detection (Nov 2025)` | RGB | 0.579 | 0.634 | 0.575 | 0.528 | 2.092 |
| #7 | `3PT-Detection (f.k.a IPT)` | RGB | 0.560 | 0.631 | 0.534 | 0.515 | 11.171 |
| #8 | `SD` | RGB | 0.545 | 0.563 | 0.605 | 0.466 | 0.808 |
| #9 | `SPOT` | RGB | 0.528 | 0.537 | 0.490 | 0.558 | 0.172 |

Key takeaways (as of 2026-12-24):
- **Fastest method above 0.55 AP:** `CadGeoH2-v5` scores **0.584 at 0.710 s/img** with **zero GroundingDINO / LLMDet**. That is +3.9 AP over the previous best sub-1s method (`SD`, 0.545 @ 0.808 s), and it also beats `3PT-Detection (Nov 2025)` (0.579 @ 2.092 s).
- **Best single-view result** among methods with full three-dataset results: `CadGeoH2-SingleAcc-v5` at **0.602**.
- **Top RGB-D methods:** our three entries are the three highest-ranked RGB-D methods. `CadGeoH2-MVMax-v5` ranks **#3 overall** at **0.607**; the two methods above it are RGB-only.

An additional private multi-view variant, `CadGeoH2-MV-v5` (zero GDINO/LLMDet), scored 0.591 (`IPD 0.610 / XYZ-IBD 0.610 / ITODD-MV 0.552`, 2.364 s/img).

---

## Method Overview

```text
Stage A: CAD-Only Onboarding (< 5 min/obj, 1x RTX A6000, 0% train_pbr, 0% val)
  CAD meshes (.ply)
    ├─► DINOv3-L 648-view RGB + Surface-Normal Template Bank (sd2, ip4)
    ├─► DisjointNeg (DINOv3-L self-audit prunes colliding metallic primitives)
    ├─► HeightMapSettle (2.5D Z-heightmap gravity settling, 960×720, 4:3)
    │     • Regime A (60%): dense bin piles (~25 boxes/img) inside 3D bin walls
    │     • Regime B (40%): sparse/coplanar multi-SKU tray scenes (~10 boxes/img)
    │     • DA-RGBN: [Gray, CLAHE, where(valid_n, Nz, Gray)] + depth dropouts
    └─► H2-DETR-X [736, 960] (18 epochs, stop_epoch=18, last.pth ONLY)

Stage B: Inference (Single Unified Global Hyperparameter Set Across All Datasets)
  Image + Depth (+ optional sibling calibrated views)
    ├─► H2-DETR-X proposals (DA-RGBN, ~36–54 ms)
    ├─► GeoBox 3D metric pre-filter + Pre-SAM2 soft dedup
    ├─► SAM 2.1-B mask refinement + GPU one-sided normals + dual-axis 3D PCA
    ├─► Top-M fast DINOv3-L RGB + Surface-Normal Tanimoto/MUSE scoring
    ├─► SelfBg-Contrast (4×3 adaptive background-cell suppression, formA)
    ├─► Mask-Box blend (0.40) + Top-2 class emission + Gaussian Soft-NMS
    │     └──► CadGeoH2-v5 (Single-View, 0.710s, zero GDINO/LLMDet)
    ├─► [Optional] MV-GeoLift (calibrated 3D consensus + occlusion handling)
    │     └──► CadGeoH2-MV-v5 (Multi-View, 2.364s, zero GDINO/LLMDet)
    └─► [Optional] WBF with zero-shot v4-acc branch (~4.5s/obj onboarding)
          ├──► CadGeoH2-SingleAcc-v5 (WBF 1.0:0.70, IoU 0.68, 3.288s)
          └──► CadGeoH2-MVMax-v5     (WBF 1.0:0.65, IoU 0.68, 4.942s)
```

### Core Technical Contributions

1. **`DisjointNeg`**: DINOv3-L self-auditing distractor pruning (`4.6–9.0s/dataset`). Compares 32 procedural industrial primitives against target CAD templates and automatically removes visually colliding metallic shapes (keeping the 4 most disjoint irregular clutter shapes).
2. **`HeightMapSettle`**: Exact 2.5D Z-heightmap lowest-potential-energy gravity settling (`8.6–15.5 ms/scene`, no PyBullet or BlenderProc required) generating dense physically grounded bin piles at native 4:3 (`960×720`).
3. **`DA-RGBN`**: Depth-adaptive 3-channel representation `[Gray, CLAHE, where(valid_n, Nz, Gray)]` simulating dark-bin exposure, 25% zero-depth frames, and 5–72% structured-light depth dropouts.
4. **`SelfBg-Contrast`**: Training-free, 0s-onboarding, `+42 ms/img` scene-adaptive `4×3` background-cell contrastive suppression (`formA`: `lam=4.0, margin=0.10`), reducing high-score background false positives on `IPD` by `-13.1%` and boosting `ITODD-MV` by `+1.05–1.40 AP`.
5. **`MV-GeoLift`**: Training-free calibrated 3D multi-view consensus with empty-space hallucination rejection, 3D self-occlusion immunity, cross-view cluster recovery, and clean single-view fallback when camera extrinsics are absent (e.g., `itoddmv/test` `scene=1, 3dlong, im_id=776`).

### Controlled CAD-to-Real Architecture Finding (`XYZ-IBD/val`)

On identical `HeightMapSettle` synthetic scenes with no real training images:
- **Low-LR pretrained ViT `H2-DETR-X` (`lr_backbone=2.5e-6`)**: `0.5980 AP` (`ClsAcc@50 = 99.6%`)
- **Full-finetuned CNN `YOLO11x` (`lr=1e-3`)**: `0.4413 AP` (overfit synthetic textures: `dummy_val = 0.946`)
- **Delta**: **`+15.67 AP`** in favor of low-LR pretrained hybrid ViT detection for CAD-to-real transfer.

---

## Strict BOP Track 11 Compliance & Onboarding Timings

- **0% `train_pbr`** used anywhere during rendering or training.
- **0% real `val`** images or annotations touched during rendering/training (`instances_dummy_val.json` = first 16 rendered training scenes only; `stop_epoch == epochs == 18`; strictly **`last.pth`**).
- **One unified dataset-agnostic recipe & hyperparameter set** across `IPD`, `XYZ-IBD`, and `ITODD-MV`.
- **Honest synchronized GPU timing** (multi-view runtime sums across all target and sibling views plus fusion overhead).

Measured on `1× NVIDIA RTX A6000` (48 GB VRAM):

| Dataset | Objects | Scenes (`RegA/RegB`) | Total Boxes | Render + `DisjointNeg` | Train (18ep) | DINOv3-L `sd2` | Total | **Per-Object** (`< 5 min`) | Loss (`first -> last`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ipd` | 10 | 2400 (`1425/975`) | 45,510 | 134.51s | 2308.81s | 51.09s | 2494.41s | **249.44s (4.16 min)** | `46.90 -> 14.57` |
| `xyzibd` | 15 | 3600 (`2163/1437`) | 69,628 | 186.28s | 3458.88s | 76.48s | 3721.64s | **248.11s (4.14 min)** | `41.77 -> 15.18` |
| `itoddmv` | 28 | 4800 (`2905/1895`) | 90,576 | 232.52s | 4531.42s | 143.45s | 4907.39s | **175.26s (2.92 min)** | `40.50 -> 14.56` |

Adding the optional zero-shot `v4-acc` branch (`~4.5s/obj`) keeps total onboarding at `<= 4.22 min/obj < 5.0 min/obj`.

---

## Local Validation Results (Amodal Bbox AP)

*(Local validation only — separate from the official hidden-test leaderboard table above.)*

| Method | `IPD val` | `XYZ-IBD val` | `ITODD-MV val` | `Mean val AP` | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `CadBinH2-v5` (detector only) | 0.4473 | 0.5980 | 0.5972 | 0.5475 | `[736, 960]`, 36–54 ms (`ClsAcc=99.6%` XYZ) |
| `CadGeoH2-v5` (`selfbg=none`) | 0.6181 | 0.6082 | 0.8152 | 0.6805 | Single-view, 0.712s |
| **`CadGeoH2-v5`** (`selfbg=formA`) | 0.6173 | 0.6082 | 0.8257 | **0.6837** | Single-view, zero GDINO/LLMDet |
| **`CadGeoH2-SingleAcc-v5`** | 0.6405 | 0.6187 | 0.8476 | **0.7023** | WBF `1.0:0.70`, IoU `0.68` |
| **`CadGeoH2-MV-v5`** | 0.6290 | 0.6078 | 0.8274 | **0.6881** | `MV-GeoLift` (`lam=0.35, rt=0.45, gr=0.35`) |
| **`CadGeoH2-MVMax-v5`** | 0.6502 | 0.6192 | 0.8480 | **0.7058** | WBF `1.0:0.65`, IoU `0.68` |

---

## Installation & Quickstart

### 1. Environment

```bash
conda create -n cadgeoh2 python=3.11 -y
conda activate cadgeoh2
pip install -r requirements.txt
pip install -e .
```

### 2. Third-Party Dependencies

`H2-DETR` and `bop_toolkit` are cloned at pinned commits without modifying this repo:

```bash
bash scripts/setup_third_party.sh
```

Download the pretrained `h2detr_x.pth` checkpoint from the official `Intellindust-AI-Lab/H2-DETR` release and place it at:

```text
third_party/H2-DETR/weights/h2detr_x.pth
```

### 3. Dataset Layout

Place BOP-Industrial datasets under `datasets/` (or override via `export BOP_PATH=/path/to/datasets`):

```text
datasets/
├── ipd/      (models/, val/, test/, test_targets_bop24.json, test_targets_multiview_bop25.json)
├── xyzibd/   (models/, val/, test/, test_targets_bop24.json, test_targets_multiview_bop25.json)
└── itoddmv/  (models/, val/, test/, test_targets_bop24.json, test_targets_multiview_bop25.json)
```

Note: `onboard_cad_render.py` reads **only** `models/obj_*.ply`, `models/models_info.json`, and the CAD-only DINOv3 template bank.

### 4. End-to-End CAD-Only Onboarding

```bash
# Automatically builds DINOv3-L template bank if missing, runs DisjointNeg +
# HeightMapSettle rendering (960x720), trains H2-DETR-X [736, 960] for 18 epochs,
# and asserts combined onboarding time < 290 s/object.
python scripts/run_onboard.py --datasets ipd xyzibd itoddmv
```

### 5. Inference Suite & Submission Packing

```bash
# Modes: fast | mv | singleacc | mvmax | all
bash scripts/run_cadgeoh2_suite.sh ipd val all
bash scripts/run_cadgeoh2_suite.sh xyzibd test fast
bash scripts/run_cadgeoh2_suite.sh itoddmv test mvmax
```

### 6. Local Validation Evaluation

```bash
python scripts/eval_bop_val.py \
  --dataset xyzibd \
  --targets val_targets_bop24_4per.json \
  --results outputs/results/CadGeoH2-v5_xyzibd-val.json \
  --bbox_type amodal
```

### Configurable Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `BOP_PATH` | `<repo>/datasets` | Root folder containing `ipd/`, `xyzibd/`, `itoddmv/` |
| `H2_DETR_DIR` | `<repo>/third_party/H2-DETR` | Path to cloned `H2-DETR` repository |
| `BOP_TOOLKIT_DIR` | `<repo>/third_party/bop_toolkit` | Path to cloned `bop_toolkit` repository |
| `CADGEOH2_CACHE_DIR` | `<repo>/outputs/cache` | Directory for CAD DINOv3/DINOv2 template banks |
| `CADGEOH2_OUTPUT_DIR` | `<repo>/outputs` | Root output directory for results and packed JSONs |
| `SAM_CACHE_DIR` | *(empty — Ultralytics default)* | Optional local directory containing `sam2.1_b.pt` |

---

## Repository Structure

```text
CadGeoH2/
├── scripts/
│   ├── setup_third_party.sh        # Clone pinned H2-DETR & bop_toolkit + mp patch
│   ├── onboard_dino_templates.py   # Build 648-view CAD-only DINOv3 RGB+Normal bank
│   ├── onboard_cad_render.py       # DisjointNeg + HeightMapSettle 960×720 DA-RGBN renderer
│   ├── make_h2detr_cfg.py          # Generate H2-DETR-X [736, 960] YAML configs
│   ├── run_onboard.py              # Unified onboarding driver + <5 min/obj assertion
│   ├── eval_bop_val.py             # BOP-Industrial local validation evaluator
│   ├── pack_submission.py          # Strip segm & validate strict pure-bbox BOP22 JSON
│   └── run_cadgeoh2_suite.sh       # Reproduce fast / mv / singleacc / mvmax
└── src/cadgeoh2/
    ├── paths.py                    # Portable env-configurable path helpers
    ├── geometry_and_dino.py        # GPU normals/PCA, DINOv3/v2 scorer, optional v4-acc proposer
    ├── cad_render_utils.py         # DisjointNeg primitives, lighting & procedural backgrounds
    ├── wbf.py                      # Class-aware WBF & honest summed-timing JSON fusion CLI
    ├── infer_h2detr.py             # Standalone H2-DETR-X inference bridge
    ├── infer_cadgeoh2.py           # CadGeoH2-v5 single-view pipeline (+ SelfBg-Contrast)
    └── infer_cadgeoh2_mv.py        # CadGeoH2-MV-v5 calibrated 3D multi-view MV-GeoLift
```

---

## License & Third-Party Notices

The original code in this repository is released under the **MIT License** (see [LICENSE](LICENSE)). External dependencies (`H2-DETR` under its Non-Commercial License, `bop_toolkit`, `DINOv3`/`DINOv2`, `SAM 2.1`, and optional proposers) are **not** redistributed here and remain subject to their respective upstream licenses.

---

## Citation

```bibtex
@misc{cadgeoh2_2026,
  title  = {CadGeoH2: Physics-Settled CAD-Only 3D Geometric Unseen Object Detection for Industrial Bin Picking},
  year   = {2026},
  note   = {BOP-Industrial Track 11 Technical Report (in preparation)}
}
```
