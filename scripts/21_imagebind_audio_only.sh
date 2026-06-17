#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"

EXP_ID="table2_imagebind_audio_only"
TRAIN_NAME="Table2_ImageBind_Audio_Only"
setup_experiment "${EXP_ID}"

OUT_DIR="${EXP_OUT_DIR}"
FINAL_CKPT="${OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_table2_single_modal_common.sh"
remember_checkpoint_state "${FINAL_CKPT}"

OUT_DIR="${OUT_DIR}" \
TRAIN_NAME="${TRAIN_NAME}" \
SPLIT_MANIFEST="${AUDIO_3_2_MANIFEST}" \
PYTHON_BIN="${PYTHON_BIN}" \
bash "${IMAGEBIND_ROOT}/run_train_imagebind_audio_single.sh"

cleanup_checkpoint_if_requested
