#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/62_run_pairwise_missing_sensitivity.sh
  bash scripts/62_run_pairwise_missing_sensitivity.sh all
  bash scripts/62_run_pairwise_missing_sensitivity.sh <pair_group>
  bash scripts/62_run_pairwise_missing_sensitivity.sh run <pair_group> <x_variant> <y_variant>

Pair groups:
  audio_proto       audio loss x prototype loss
  audio_decouple    audio loss x VCE decoupling loss
  proto_decouple    prototype loss x VCE decoupling loss
  frames_clips      visual frame number x audio clip number
  vce_audio_vce     visual VCE queries x Audio-VCE queries

This script only runs the missing off-cross cells needed to complete the
pairwise tables in docs/sensitivity_pairwise_tables.tex.
Checkpoints are not saved.

Examples:
  bash scripts/62_run_pairwise_missing_sensitivity.sh audio_proto
  bash scripts/62_run_pairwise_missing_sensitivity.sh run frames_clips f6 c30
EOF
}

variant_value() {
  case "$1" in
    a03) echo "0.3" ;;
    a06) echo "0.6" ;;
    a09) echo "0.9" ;;
    a12) echo "1.2" ;;
    a15) echo "1.5" ;;
    p00) echo "0.0" ;;
    p005) echo "0.05" ;;
    p015) echo "0.15" ;;
    p030) echo "0.30" ;;
    d00) echo "0.0" ;;
    d001) echo "0.01" ;;
    d005) echo "0.05" ;;
    d010) echo "0.10" ;;
    f2) echo "2" ;;
    f4) echo "4" ;;
    f6) echo "6" ;;
    f8) echo "8" ;;
    c10) echo "10" ;;
    c20) echo "20" ;;
    c30) echo "30" ;;
    q3) echo "3" ;;
    q5) echo "5" ;;
    q7) echo "7" ;;
    q9) echo "9" ;;
    aq2) echo "2" ;;
    aq4) echo "4" ;;
    aq6) echo "6" ;;
    aq8) echo "8" ;;
    *)
      echo "Unknown variant: $1" >&2
      return 1
      ;;
  esac
}

run_group() {
  local group="$1"
  case "${group}" in
    audio_proto)
      for a in a03 a06 a09 a15; do
        for p in p00 p005 p030; do
          bash "$0" run "${group}" "${a}" "${p}"
        done
      done
      ;;
    audio_decouple)
      for a in a03 a06 a09 a15; do
        for d in d00 d001 d010; do
          bash "$0" run "${group}" "${a}" "${d}"
        done
      done
      ;;
    proto_decouple)
      for p in p00 p005 p030; do
        for d in d00 d001 d010; do
          bash "$0" run "${group}" "${p}" "${d}"
        done
      done
      ;;
    frames_clips)
      for f in f2 f6 f8; do
        for c in c10 c30; do
          bash "$0" run "${group}" "${f}" "${c}"
        done
      done
      ;;
    vce_audio_vce)
      for q in q3 q7 q9; do
        for aq in aq2 aq6 aq8; do
          bash "$0" run "${group}" "${q}" "${aq}"
        done
      done
      ;;
    *)
      echo "Unsupported pair group: ${group}" >&2
      usage >&2
      exit 1
      ;;
  esac
}

if [ $# -eq 0 ] || [ "${1:-}" = "all" ]; then
  for group in audio_proto audio_decouple proto_decouple frames_clips vce_audio_vce; do
    run_group "${group}"
  done
  exit 0
fi

if [ "${1:-}" = "list" ] || [ "${1:-}" = "-h" ] || [ "${1:-}" = "--help" ]; then
  usage
  exit 0
fi

if [ "${1:-}" != "run" ]; then
  run_group "$1"
  exit 0
fi

if [ $# -ne 4 ]; then
  usage >&2
  exit 1
fi

PAIR_GROUP="$2"
X_VARIANT="$3"
Y_VARIANT="$4"

# Base configuration follows scripts/13_finetune_ours_main.sh.
VISUAL_STAGE1_VARIANT="${VISUAL_STAGE1_VARIANT:-frame}"
FINETUNE_USE_FLOW_MASK="${FINETUNE_USE_FLOW_MASK:-1}"
FLOW_MASK_MODE="${FLOW_MASK_MODE:-frame}"

LOSS_WEIGHT_VISION="0.3"
LOSS_WEIGHT_AUDIO="1.2"
AUDIO_PROTO_LOSS_WEIGHT="0.15"
VCE_DECOUPLE_WEIGHT="0.05"
VCE_NUM_QUERIES="5"
AUDIO_VCE_NUM_QUERIES="4"
NUM_FRAMES="${FINETUNE_NUM_FRAMES:-4}"
CLIPS_PER_VIDEO="20"

case "${PAIR_GROUP}" in
  audio_proto)
    LOSS_WEIGHT_AUDIO="$(variant_value "${X_VARIANT}")"
    AUDIO_PROTO_LOSS_WEIGHT="$(variant_value "${Y_VARIANT}")"
    ;;
  audio_decouple)
    LOSS_WEIGHT_AUDIO="$(variant_value "${X_VARIANT}")"
    VCE_DECOUPLE_WEIGHT="$(variant_value "${Y_VARIANT}")"
    ;;
  proto_decouple)
    AUDIO_PROTO_LOSS_WEIGHT="$(variant_value "${X_VARIANT}")"
    VCE_DECOUPLE_WEIGHT="$(variant_value "${Y_VARIANT}")"
    ;;
  frames_clips)
    NUM_FRAMES="$(variant_value "${X_VARIANT}")"
    CLIPS_PER_VIDEO="$(variant_value "${Y_VARIANT}")"
    ;;
  vce_audio_vce)
    VCE_NUM_QUERIES="$(variant_value "${X_VARIANT}")"
    AUDIO_VCE_NUM_QUERIES="$(variant_value "${Y_VARIANT}")"
    ;;
  *)
    echo "Unsupported pair group: ${PAIR_GROUP}" >&2
    usage >&2
    exit 1
    ;;
esac

resolve_stage1_visual_init
resolve_stage2_audio_init
build_stage3_flow_args

EXP_ID="stage3_pairwise_${PAIR_GROUP}_${X_VARIANT}_${Y_VARIANT}_${VISUAL_INIT_TAG}_audio32"
TRAIN_NAME="Stage3_Pairwise_${PAIR_GROUP}_${X_VARIANT}_${Y_VARIANT}_${VISUAL_INIT_LABEL}"
EXP_OUT_DIR="${OUTPUT_ROOT}/${EXP_ID}"
FINAL_LOG="${EXP_OUT_DIR}/${TRAIN_NAME}_log.log"

if [ "${SKIP_COMPLETED:-1}" = "1" ] && [ -f "${FINAL_LOG}" ] && rg -q "Best Fused Accuracy:" "${FINAL_LOG}"; then
  echo "[SKIP] completed: ${EXP_ID}"
  exit 0
fi

setup_experiment "${EXP_ID}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_STEPS="${FINETUNE_NUM_STEPS:-4000}"
FINAL_CKPT="${EXP_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
remember_checkpoint_state "${FINAL_CKPT}"
remove_final_checkpoint() {
  if [ -f "${FINAL_CKPT}" ]; then
    rm -f "${FINAL_CKPT}"
    echo "checkpoint_removed: ${FINAL_CKPT}"
  fi
}
trap remove_final_checkpoint EXIT

echo "pair_group:           ${PAIR_GROUP}"
echo "x_variant:            ${X_VARIANT}"
echo "y_variant:            ${Y_VARIANT}"
echo "loss_weight_audio:    ${LOSS_WEIGHT_AUDIO}"
echo "audio_proto_weight:   ${AUDIO_PROTO_LOSS_WEIGHT}"
echo "vce_decouple_weight:  ${VCE_DECOUPLE_WEIGHT}"
echo "vce_num_queries:      ${VCE_NUM_QUERIES}"
echo "audio_vce_queries:    ${AUDIO_VCE_NUM_QUERIES}"
echo "num_sampled_frames:   ${NUM_FRAMES}"
echo "clips_per_video:      ${CLIPS_PER_VIDEO}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${SRC_ROOT}/train_imagebind_fgclip_fusion_vce.py" \
  --name "${TRAIN_NAME}" \
  --image_root "${IMAGE_ROOT}" \
  --audio_root "${AUDIO_ROOT}" \
  --output_dir "${EXP_OUT_DIR}" \
  --imagebind_root "${IMAGEBIND_ROOT}" \
  --fgclip_root "${FGCLIP_ROOT}" \
  --video_encoder_type vit \
  --vit_model_type ViT-B_16 \
  --vit_img_size 448 \
  --vit_pretrained_dir "${VIT_INIT_NPZ}" \
  --vit_checkpoint_path "" \
  --audio_checkpoint_path "" \
  --init_vision_fusion_checkpoint "${RESOLVED_VISUAL_PRETRAIN_CKPT}" \
  --init_audio_fusion_checkpoint "${RESOLVED_AUDIO_PRETRAIN_CKPT}" \
  --split_manifest "${AUDIO_3_2_MANIFEST}" \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --num_workers 8 \
  --num_steps "${NUM_STEPS}" \
  --warmup_steps 500 \
  --eval_every 100 \
  --early_stop_patience 6 \
  --early_stop_min_steps 800 \
  --weight_decay 0.01 \
  --label_smoothing 0.05 \
  --audio_mode partial \
  --vision_mode partial \
  --audio_unfreeze_last_n_blocks 6 \
  --vision_unfreeze_last_n_layers 2 \
  --lr_head 1e-4 \
  --lr_audio 1.5e-5 \
  --lr_vision 1e-6 \
  --loss_weight_fused 1.0 \
  --loss_weight_vision "${LOSS_WEIGHT_VISION}" \
  --loss_weight_audio "${LOSS_WEIGHT_AUDIO}" \
  --fusion_dim 512 \
  --dropout 0.1 \
  --audio_logit_alpha_init 0.3 \
  --fusion_strategy uncertainty_weighted \
  --fusion_backprop_mode coupled \
  --uncertainty_metric entropy \
  --uncertainty_temperature 1.0 \
  --use_ogm_v2 \
  --ogm_strength 0.6 \
  --ogm_min_scale 0.6 \
  --ogm_warmup_steps 400 \
  --ogm_ratio_threshold 2.0 \
  --ogm_ge_base_std 0.001 \
  --audio_proto_loss_weight "${AUDIO_PROTO_LOSS_WEIGHT}" \
  --audio_proto_temperature 0.12 \
  --audio_proto_momentum 0.9 \
  --audio_proto_start_step 500 \
  --audio_proto_end_step 1800 \
  --best_ckpt_audio_weight 0.55 \
  --best_ckpt_metric fused_pair_acc \
  --no_save_checkpoint \
  --vce_num_queries "${VCE_NUM_QUERIES}" \
  --vce_num_heads 8 \
  --vce_dropout 0.1 \
  --vce_cls_residual_weight 0.5 \
  --vce_decouple_weight "${VCE_DECOUPLE_WEIGHT}" \
  --vce_decouple_start_step 100 \
  --vce_decouple_end_step 800 \
  --use_audio_vce \
  --audio_vce_num_queries "${AUDIO_VCE_NUM_QUERIES}" \
  --audio_vce_num_heads 8 \
  --audio_vce_dropout 0.1 \
  --audio_vce_cls_residual_weight 0.5 \
  "${FLOW_ARGS[@]}" \
  --clip_duration 2 \
  --clips_per_video "${CLIPS_PER_VIDEO}" \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames "${NUM_FRAMES}" \
  --require_cuda

echo ""
echo "============================================================"
echo ""
print_av_metrics_at_best_step "${FINAL_LOG}"
echo "visual_pretrain_variant: ${VISUAL_INIT_TAG}"
echo "visual_pretrain_ckpt:    ${RESOLVED_VISUAL_PRETRAIN_CKPT}"
echo "audio_pretrain_ckpt:     ${RESOLVED_AUDIO_PRETRAIN_CKPT}"
echo "log: ${FINAL_LOG}"
remove_final_checkpoint
cleanup_checkpoint_if_requested
echo "============================================================"
