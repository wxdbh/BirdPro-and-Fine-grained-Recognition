#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_table2_single_modal_common.sh"

EXP_ID="table2_imagebind_av_baseline_audio32"
TRAIN_NAME="Table2_ImageBind_AV_Baseline"
setup_experiment "${EXP_ID}"

OUT_DIR="${EXP_OUT_DIR}"
FINAL_CKPT="${OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
FINAL_LOG="${OUT_DIR}/${TRAIN_NAME}_log.log"
remember_checkpoint_state "${FINAL_CKPT}"

OUT_DIR="${OUT_DIR}" \
TRAIN_NAME="${TRAIN_NAME}" \
SPLIT_MANIFEST="${AUDIO_3_2_MANIFEST}" \
PYTHON_BIN="${PYTHON_BIN}" \
bash "${IMAGEBIND_ROOT}/run_train_imagebind_vit_fusion_baseline_manifest.sh"

echo ""
echo "============================================================"
echo ""
print_av_metrics_at_best_step "${FINAL_LOG}"
echo "log: ${FINAL_LOG}"
cleanup_checkpoint_if_requested
echo "============================================================"
