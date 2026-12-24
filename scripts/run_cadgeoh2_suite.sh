#!/usr/bin/env bash
set -euo pipefail

# Unified BOP-Industrial Track 11 v5 inference & submission packing suite.
# Usage: bash scripts/run_cadgeoh2_suite.sh <ipd|xyzibd|itoddmv> [val|test] [fast|mv|singleacc|mvmax|all]

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <ipd|xyzibd|itoddmv> [val|test] [fast|mv|singleacc|mvmax|all]" >&2
  exit 1
fi

DS="$1"
SPLIT="${2:-test}"
MODE="${3:-all}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"
export BOP_PATH="${BOP_PATH:-${REPO_ROOT}/datasets}"
export H2_DETR_DIR="${H2_DETR_DIR:-${REPO_ROOT}/third_party/H2-DETR}"
export BOP_TOOLKIT_DIR="${BOP_TOOLKIT_DIR:-${REPO_ROOT}/third_party/bop_toolkit}"
export CADGEOH2_CACHE_DIR="${CADGEOH2_CACHE_DIR:-${REPO_ROOT}/outputs/cache}"
export CADGEOH2_OUTPUT_DIR="${CADGEOH2_OUTPUT_DIR:-${REPO_ROOT}/outputs}"

CFG="${H2_DETR_DIR}/configs/bop/h2detr_t11_v5_${DS}.yml"
CKPT="${RUNS_ROOT:-${REPO_ROOT}/runs}/${DS}_cad_binh2_v5/last.pth"
CLASS_MAP="${ONBOARD_ROOT:-${REPO_ROOT}/onboard_data}/${DS}/class_map.json"
RES_DIR="${CADGEOH2_OUTPUT_DIR}/results"
SUB_DIR="${CADGEOH2_OUTPUT_DIR}/submissions"
mkdir -p "${RES_DIR}" "${SUB_DIR}"

if [[ "${SPLIT}" == "val" ]]; then
  if [[ "${DS}" == "xyzibd" ]]; then
    TARGETS="val_targets_bop24_4per.json"
  else
    TARGETS="val_targets_bop24_all.json"
  fi
else
  TARGETS="test_targets_bop24.json"
fi

FAST_JSON="${RES_DIR}/CadGeoH2-v5_${DS}-${SPLIT}.json"
MV_JSON="${RES_DIR}/CadGeoH2-MV-v5_${DS}-${SPLIT}.json"
V4_ACC_JSON="${RES_DIR}/v4-acc_${DS}-${SPLIT}.json"
SINGLEACC_JSON="${RES_DIR}/CadGeoH2-SingleAcc-v5_${DS}-${SPLIT}.json"
MVMAX_JSON="${RES_DIR}/CadGeoH2-MVMax-v5_${DS}-${SPLIT}.json"

run_fast() {
  echo "=== [CadGeoH2-v5] ${DS} (${SPLIT}) ==="
  python -u -m cadgeoh2.infer_cadgeoh2 \
    --config "${CFG}" --checkpoint "${CKPT}" --class_map "${CLASS_MAP}" \
    --dataset "${DS}" --split "${SPLIT}" --targets "${TARGETS}" \
    --img_h 736 --img_w 960 --input_mode dargbn \
    --pre_thr 0.035 --pre_dedup_iou 0.78 --max_props 80 \
    --sam_model sam2.1_b.pt --sam_half \
    --dino_model vit_large_patch16_dinov3.lvd1689m --dino_size 256 \
    --n_subdiv 2 --n_inplane 4 --top_m 4 --norm_weight 0.35 \
    --alpha 0.25 --beta 1.0 --gamma 1.0 --rel_w 0.20 --box_blend_w 0.40 \
    --soft_nms_iou 0.65 --soft_nms_sigma 0.35 --prom_pen 1.0 \
    --top_k_cls 2 --top_k_ratio 0.88 \
    --selfbg_mode formA --selfbg_lam 4.0 --selfbg_margin 0.10 \
    --cache_dir "${CADGEOH2_CACHE_DIR}" \
    --tag CadGeoH2-v5 --out_path "${FAST_JSON}"
  python -u "${REPO_ROOT}/scripts/pack_submission.py" \
    --src "${FAST_JSON}" \
    --dst "${SUB_DIR}/CadGeoH2-v5/CadGeoH2-v5_${DS}-${SPLIT}.json" \
    --dataset "${DS}" --targets "${TARGETS}"
}

run_mv() {
  echo "=== [CadGeoH2-MV-v5] ${DS} (${SPLIT}) ==="
  python -u -m cadgeoh2.infer_cadgeoh2_mv \
    --config "${CFG}" --checkpoint "${CKPT}" --class_map "${CLASS_MAP}" \
    --dataset "${DS}" --split "${SPLIT}" \
    --img_h 736 --img_w 960 --input_mode dargbn --sibling_mode full_cadgeoh2 \
    --pre_thr 0.035 --pre_dedup_iou 0.78 --max_props 80 --sib_max_props 48 \
    --sam_model sam2.1_b.pt \
    --dino_model vit_large_patch16_dinov3.lvd1689m --dino_size 256 \
    --n_subdiv 2 --norm_weight 0.35 \
    --alpha 0.25 --beta 1.0 --gamma 1.0 --rel_w 0.20 --box_blend_w 0.40 \
    --soft_nms_iou 0.65 --soft_nms_sigma 0.35 --prom_pen 1.0 \
    --top_k_cls 2 --top_k_ratio 0.88 \
    --selfbg_mode formA --selfbg_lam 4.0 --selfbg_margin 0.10 \
    --lam_mv 0.35 --rec_thr 0.45 --gamma_rec 0.35 \
    --cache_dir "${CADGEOH2_CACHE_DIR}" \
    --tag CadGeoH2-MV-v5 --out_path "${MV_JSON}"
  python -u "${REPO_ROOT}/scripts/pack_submission.py" \
    --src "${MV_JSON}" \
    --dst "${SUB_DIR}/CadGeoH2-MV-v5/CadGeoH2-MV-v5_${DS}-${SPLIT}.json" \
    --dataset "${DS}" --targets "${TARGETS}"
}

ensure_v4_acc() {
  if [[ ! -f "${V4_ACC_JSON}" ]]; then
    echo "=== [v4-acc optional zero-shot branch] ${DS} (${SPLIT}) ==="
    python -u -m cadgeoh2.geometry_and_dino \
      --dataset "${DS}" --split "${SPLIT}" --targets "${TARGETS}" \
      --dino_model vit_large_patch16_dinov3.lvd1689m --dino_size 256 \
      --dino_model_2 vit_giant_patch14_reg4_dinov2.lvd142m --dino_size_2 224 --dino_w2 0.5 \
      --proposer mm_gdino_large --box_thr 0.08 --dark_rescue \
      --use_normals --norm_weight 0.35 --n_subdiv 1 --n_inplane 4 --top_k_cls 1 \
      --use_geom3d --use_plane_filter --box_source blend \
      --score_thr 0.01 --same_nms_iou 0.50 --cross_nms_iou 0.72 \
      --cache_dir "${CADGEOH2_CACHE_DIR}" \
      --tag v4-acc --out_path "${V4_ACC_JSON}"
  fi
}

run_singleacc() {
  [[ -f "${FAST_JSON}" ]] || run_fast
  ensure_v4_acc
  echo "=== [CadGeoH2-SingleAcc-v5] ${DS} (${SPLIT}) ==="
  python -u -m cadgeoh2.wbf \
    --inputs "${FAST_JSON}" "${V4_ACC_JSON}" \
    --weights 1.0 0.70 --wbf_iou 0.68 \
    --out_path "${SINGLEACC_JSON}"
  python -u "${REPO_ROOT}/scripts/pack_submission.py" \
    --src "${SINGLEACC_JSON}" \
    --dst "${SUB_DIR}/CadGeoH2-SingleAcc-v5/CadGeoH2-SingleAcc-v5_${DS}-${SPLIT}.json" \
    --dataset "${DS}" --targets "${TARGETS}"
}

run_mvmax() {
  [[ -f "${MV_JSON}" ]] || run_mv
  ensure_v4_acc
  echo "=== [CadGeoH2-MVMax-v5] ${DS} (${SPLIT}) ==="
  python -u -m cadgeoh2.wbf \
    --inputs "${MV_JSON}" "${V4_ACC_JSON}" \
    --weights 1.0 0.65 --wbf_iou 0.68 \
    --out_path "${MVMAX_JSON}"
  python -u "${REPO_ROOT}/scripts/pack_submission.py" \
    --src "${MVMAX_JSON}" \
    --dst "${SUB_DIR}/CadGeoH2-MVMax-v5/CadGeoH2-MVMax-v5_${DS}-${SPLIT}.json" \
    --dataset "${DS}" --targets "${TARGETS}"
}

case "${MODE}" in
  fast) run_fast ;;
  mv) run_mv ;;
  singleacc) run_singleacc ;;
  mvmax) run_mvmax ;;
  all)
    run_fast
    run_mv
    run_singleacc
    run_mvmax
    ;;
  *)
    echo "Unknown MODE: ${MODE} (expected fast|mv|singleacc|mvmax|all)" >&2
    exit 1
    ;;
esac

echo "=== [DONE] MODE=${MODE} DS=${DS} SPLIT=${SPLIT} ==="
