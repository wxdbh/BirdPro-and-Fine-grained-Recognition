#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_table2_single_modal_common.sh"

EXP_ID="table2_fgclip_imagebind_av_baseline_audio32"
TRAIN_NAME="Table2_FGCLIP_ImageBind_AV_Baseline"
setup_experiment "${EXP_ID}"

OUT_DIR="${EXP_OUT_DIR}"
FINAL_CKPT="${OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
FINAL_LOG="${OUT_DIR}/${TRAIN_NAME}_log.log"
remember_checkpoint_state "${FINAL_CKPT}"
FGCLIP_PYTHON_BIN="$(prefer_python_with_modules transformers pytorchvideo ftfy)" || true
if [ "${FGCLIP_PYTHON_BIN}" != "${PYTHON_BIN}" ]; then
  echo "[INFO] Switching FG-CLIP baseline Python to: ${FGCLIP_PYTHON_BIN}"
fi
if ! python_has_modules "${FGCLIP_PYTHON_BIN}" transformers pytorchvideo ftfy; then
  echo "[ERROR] No usable Python with transformers, pytorchvideo, and ftfy found for FG-CLIP baseline." >&2
  echo "[ERROR] Current env status:" >&2
  echo "[ERROR]   ${PYTHON_BIN}" >&2
  echo "[ERROR] Fallback env status:" >&2
  echo "[ERROR]   /public/home/cit_bohandeng/.conda/envs/img/bin/python" >&2
  exit 1
fi

OUT_DIR="${OUT_DIR}" \
TRAIN_NAME="${TRAIN_NAME}" \
SPLIT_MANIFEST="${AUDIO_3_2_MANIFEST}" \
FGCLIP_ROOT="${FGCLIP_ROOT}" \
PYTHON_BIN="${FGCLIP_PYTHON_BIN}" \
bash "${IMAGEBIND_ROOT}/run_train_fgclip_imagebind_fixed_alpha_baseline_manifest.sh"

echo ""
echo "============================================================"
echo ""
print_av_metrics_at_best_step "${FINAL_LOG}"
echo "log: ${FINAL_LOG}"
cleanup_checkpoint_if_requested
echo "============================================================"
