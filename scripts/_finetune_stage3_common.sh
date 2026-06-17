#!/bin/bash

STAGE3_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESOLVED_VISUAL_PRETRAIN_CKPT=""
RESOLVED_AUDIO_PRETRAIN_CKPT=""
VISUAL_TEMP_CKPT_AUTO=0
AUDIO_TEMP_CKPT_AUTO=0

resolve_stage1_visual_init() {
  if [ -n "${VISUAL_PRETRAIN_CKPT:-}" ]; then
    VISUAL_INIT_TAG="custom"
    VISUAL_INIT_LABEL="Custom"
    RESOLVED_VISUAL_PRETRAIN_CKPT="${VISUAL_PRETRAIN_CKPT}"
  else
    local variant="${VISUAL_STAGE1_VARIANT:-frame}"
    case "${variant}" in
      softgate)
        VISUAL_INIT_TAG="softgate"
        VISUAL_INIT_LABEL="SoftGate"
        RESOLVED_VISUAL_PRETRAIN_CKPT="${WEIGHTS_V_ROOT}/stage1_pretrain_visual_ofm_vce_softgate_audio32/Stage1_Visual_OFM_VCE_SoftGate_checkpoint.pth"
        ;;
      frame)
        VISUAL_INIT_TAG="frame"
        VISUAL_INIT_LABEL="Frame"
        RESOLVED_VISUAL_PRETRAIN_CKPT="${WEIGHTS_V_ROOT}/stage1_pretrain_visual_ofm_vce_frame_audio32/Stage1_Visual_OFM_VCE_Frame_checkpoint.pth"
        ;;
      noflow)
        VISUAL_INIT_TAG="noflow"
        VISUAL_INIT_LABEL="NoFlow"
        RESOLVED_VISUAL_PRETRAIN_CKPT="${WEIGHTS_V_ROOT}/stage1_pretrain_visual_vce_noflow_audio32/Stage1_Visual_VCE_NoFlow_checkpoint.pth"
        ;;
      video)
        VISUAL_INIT_TAG="video"
        VISUAL_INIT_LABEL="Video"
        RESOLVED_VISUAL_PRETRAIN_CKPT="${WEIGHTS_V_ROOT}/stage1_pretrain_visual_ofm_vce_audio32/Stage1_Visual_OFM_VCE_checkpoint.pth"
        ;;
      *)
        echo "Unsupported VISUAL_STAGE1_VARIANT: ${variant}" >&2
        return 1
        ;;
    esac
  fi

  if [ ! -f "${RESOLVED_VISUAL_PRETRAIN_CKPT}" ]; then
    local regen_script=""
    case "${VISUAL_INIT_TAG}" in
      softgate) regen_script="${STAGE3_SCRIPT_DIR}/01c_pretrain_visual_ofm_vce_softgate.sh" ;;
      frame) regen_script="${STAGE3_SCRIPT_DIR}/01b_pretrain_visual_ofm_vce_frame.sh" ;;
      noflow) regen_script="${STAGE3_SCRIPT_DIR}/01a_pretrain_visual_vce_noflow.sh" ;;
      video) regen_script="${STAGE3_SCRIPT_DIR}/01_pretrain_visual_ofm_vce.sh" ;;
      custom)
        echo "Visual pretrain checkpoint not found: ${RESOLVED_VISUAL_PRETRAIN_CKPT}" >&2
        return 1
        ;;
    esac
    if [ -n "${regen_script}" ] && [ -f "${regen_script}" ]; then
      echo "[INFO] Missing visual checkpoint, regenerating via: ${regen_script}"
      KEEP_CKPT=1 bash "${regen_script}"
      VISUAL_TEMP_CKPT_AUTO=1
    fi
    if [ ! -f "${RESOLVED_VISUAL_PRETRAIN_CKPT}" ]; then
      echo "Visual pretrain checkpoint not found: ${RESOLVED_VISUAL_PRETRAIN_CKPT}" >&2
      return 1
    fi
  fi
}

resolve_stage2_audio_init() {
  RESOLVED_AUDIO_PRETRAIN_CKPT="${AUDIO_PRETRAIN_CKPT:-${WEIGHTS_A_ROOT}/stage2_pretrain_audio_teacher_audio32/Stage2_Audio_Teacher_Distill_checkpoint.pth}"
  if [ ! -f "${RESOLVED_AUDIO_PRETRAIN_CKPT}" ]; then
    local regen_script="${STAGE3_SCRIPT_DIR}/02_pretrain_audio_teacher_distill.sh"
    if [ -f "${regen_script}" ]; then
      echo "[INFO] Missing audio checkpoint, regenerating via: ${regen_script}"
      KEEP_CKPT=1 bash "${regen_script}"
      AUDIO_TEMP_CKPT_AUTO=1
    fi
    if [ ! -f "${RESOLVED_AUDIO_PRETRAIN_CKPT}" ]; then
      echo "Audio pretrain checkpoint not found: ${RESOLVED_AUDIO_PRETRAIN_CKPT}" >&2
      return 1
    fi
  fi
}

build_stage3_flow_args() {
  FLOW_ARGS=()
  if [ "${FINETUNE_USE_FLOW_MASK:-1}" != "1" ]; then
    return 0
  fi

  FLOW_ARGS=(
    --use_flow_spatial_mask
    --flow_guide_root "${FLOW_GUIDE_ROOT}"
    --flow_mask_alpha "${FLOW_MASK_ALPHA:-0.85}"
    --flow_mask_mode "${FLOW_MASK_MODE:-video}"
    --flow_mask_gamma "${FLOW_MASK_GAMMA:-1.0}"
    --flow_mask_area_thresh "${FLOW_MASK_AREA_THRESH:-0.55}"
    --flow_mask_area_ratio_low "${FLOW_MASK_AREA_RATIO_LOW:-0.20}"
    --flow_mask_area_ratio_high "${FLOW_MASK_AREA_RATIO_HIGH:-0.45}"
  )

  if [ -n "${FLOW_META_ROOT:-}" ]; then
    FLOW_ARGS+=(--flow_meta_root "${FLOW_META_ROOT}")
  fi
  if [ "${FLOW_MASK_AUTO_GATE:-1}" = "1" ]; then
    FLOW_ARGS+=(--flow_mask_auto_gate)
  fi
  if [ "${STRICT_FLOW_GUIDE_ALIGNMENT:-1}" = "1" ]; then
    FLOW_ARGS+=(--strict_guide_alignment)
  fi
}

remember_checkpoint_state() {
  CKPT_TARGET="$1"
  CKPT_EXISTED_BEFORE=0
  if [ -f "${CKPT_TARGET}" ]; then
    CKPT_EXISTED_BEFORE=1
  fi
}

cleanup_checkpoint_if_requested() {
  if [ "${KEEP_CKPT:-0}" = "1" ]; then
    return 0
  fi
  if [ -n "${CKPT_TARGET:-}" ] && [ "${CKPT_EXISTED_BEFORE:-0}" = "0" ] && [ -f "${CKPT_TARGET}" ]; then
    rm -f "${CKPT_TARGET}"
    echo "checkpoint_removed: ${CKPT_TARGET}"
  fi
  if [ "${VISUAL_TEMP_CKPT_AUTO:-0}" = "1" ] && [ -n "${RESOLVED_VISUAL_PRETRAIN_CKPT:-}" ] && [ -f "${RESOLVED_VISUAL_PRETRAIN_CKPT}" ]; then
    rm -f "${RESOLVED_VISUAL_PRETRAIN_CKPT}"
    echo "checkpoint_removed: ${RESOLVED_VISUAL_PRETRAIN_CKPT}"
  fi
  if [ "${AUDIO_TEMP_CKPT_AUTO:-0}" = "1" ] && [ -n "${RESOLVED_AUDIO_PRETRAIN_CKPT:-}" ] && [ -f "${RESOLVED_AUDIO_PRETRAIN_CKPT}" ]; then
    rm -f "${RESOLVED_AUDIO_PRETRAIN_CKPT}"
    echo "checkpoint_removed: ${RESOLVED_AUDIO_PRETRAIN_CKPT}"
  fi
}
