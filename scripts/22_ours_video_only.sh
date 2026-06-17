#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"

VARIANT="${OURS_VIDEO_VARIANT:-frame}"

case "${VARIANT}" in
  frame)
    TARGET_SCRIPT="${SCRIPT_DIR}/01b_pretrain_visual_ofm_vce_frame.sh"
    TARGET_LOG="${PROJECT_ROOT}/logs/stage1_pretrain_visual_ofm_vce_frame_audio32.log"
    FINAL_CKPT="${PROJECT_ROOT}/weights/V/stage1_pretrain_visual_ofm_vce_frame_audio32/Stage1_Visual_OFM_VCE_Frame_checkpoint.pth"
    ;;
  noflow)
    TARGET_SCRIPT="${SCRIPT_DIR}/01a_pretrain_visual_vce_noflow.sh"
    TARGET_LOG="${PROJECT_ROOT}/logs/stage1_pretrain_visual_vce_noflow_audio32.log"
    FINAL_CKPT="${PROJECT_ROOT}/weights/V/stage1_pretrain_visual_vce_noflow_audio32/Stage1_Visual_VCE_NoFlow_checkpoint.pth"
    ;;
  video)
    TARGET_SCRIPT="${SCRIPT_DIR}/01_pretrain_visual_ofm_vce.sh"
    TARGET_LOG="${PROJECT_ROOT}/logs/stage1_pretrain_visual_ofm_vce_audio32.log"
    FINAL_CKPT="${PROJECT_ROOT}/weights/V/stage1_pretrain_visual_ofm_vce_audio32/Stage1_Visual_OFM_VCE_checkpoint.pth"
    ;;
  *)
    echo "Unsupported OURS_VIDEO_VARIANT: ${VARIANT}" >&2
    exit 1
    ;;
esac

remember_checkpoint_state "${FINAL_CKPT}"

echo "============================================================"
echo " Ours Video-only Wrapper"
echo " variant: ${VARIANT}"
echo " script : ${TARGET_SCRIPT}"
echo "============================================================"

bash "${TARGET_SCRIPT}"

echo ""
echo "============================================================"
echo ""
print_stage1_best_video_metric "${TARGET_LOG}"
echo "log: ${TARGET_LOG}"
cleanup_checkpoint_if_requested
echo "============================================================"
