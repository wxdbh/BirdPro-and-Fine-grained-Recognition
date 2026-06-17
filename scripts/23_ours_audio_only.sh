#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"

TARGET_SCRIPT="${SCRIPT_DIR}/02_pretrain_audio_teacher_distill.sh"
TARGET_LOG="${PROJECT_ROOT}/logs/stage2_pretrain_audio_teacher_audio32.log"
FINAL_CKPT="${PROJECT_ROOT}/weights/A/stage2_pretrain_audio_teacher_audio32/Stage2_Audio_Teacher_Distill_checkpoint.pth"
remember_checkpoint_state "${FINAL_CKPT}"

echo "============================================================"
echo " Ours Audio-only Wrapper"
echo " script: ${TARGET_SCRIPT}"
echo "============================================================"

bash "${TARGET_SCRIPT}"

echo ""
echo "============================================================"
echo ""
print_stage2_best_audio_metric "${TARGET_LOG}"
echo "log: ${TARGET_LOG}"
cleanup_checkpoint_if_requested
echo "============================================================"
