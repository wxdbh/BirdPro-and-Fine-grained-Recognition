#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"

usage() {
  cat <<'EOF'
Usage:
  bash scripts/60_sensitivity_model_config.sh list
  bash scripts/60_sensitivity_model_config.sh <group> <variant>
  bash scripts/60_sensitivity_model_config.sh <group>
  bash scripts/60_sensitivity_model_config.sh all

Groups and variants:
  loss_audio:         a03 a06 a09 a12 a15
  loss_proto:         p00 p005 p015 p030
  loss_decouple:      d00 d001 d005 d010
  visual_frames:      f2 f4 f6 f8
  audio_clips:        c10 c20 c30
  vce_queries:        q3 q5 q7 q9
  audio_vce_queries:  aq2 aq4 aq6 aq8
  modules:            full no_ogm no_proto no_audio_vce no_flow

Default base is Stage3_Ours_Main_Frame. Checkpoints are not saved.
Override runtime with FINETUNE_NUM_STEPS, FINETUNE_BATCH_SIZE, CUDA_VISIBLE_DEVICES.
EOF
}

variants_for_group() {
  case "$1" in
    loss_audio) echo "a03 a06 a09 a12 a15" ;;
    loss_proto) echo "p00 p005 p015 p030" ;;
    loss_decouple) echo "d00 d001 d005 d010" ;;
    visual_frames) echo "f2 f4 f6 f8" ;;
    audio_clips) echo "c10 c20 c30" ;;
    vce_queries) echo "q3 q5 q7 q9" ;;
    audio_vce_queries) echo "aq2 aq4 aq6 aq8" ;;
    modules) echo "full no_ogm no_proto no_audio_vce no_flow" ;;
    *) return 1 ;;
  esac
}

run_child_sweep() {
  local group="$1"
  local variants
  variants="$(variants_for_group "${group}")"
  for variant in ${variants}; do
    bash "$0" "${group}" "${variant}"
  done
}

if [ "${1:-}" = "list" ] || [ $# -eq 0 ]; then
  usage
  exit 0
fi

if [ "${1:-}" = "all" ]; then
  for group in loss_audio loss_proto loss_decouple visual_frames audio_clips vce_queries audio_vce_queries modules; do
    run_child_sweep "${group}"
  done
  exit 0
fi

GROUP="$1"
if [ $# -eq 1 ]; then
  run_child_sweep "${GROUP}"
  exit 0
fi
VARIANT="$2"

case " $(variants_for_group "${GROUP}") " in
  *" ${VARIANT} "*) ;;
  *)
    echo "Unsupported sensitivity variant: ${GROUP}/${VARIANT}" >&2
    usage >&2
    exit 1
    ;;
esac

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
USE_AUDIO_VCE="1"
USE_OGM_V2="1"
OGM_GE_BASE_STD="0.001"

case "${GROUP}/${VARIANT}" in
  loss_audio/a03) LOSS_WEIGHT_AUDIO="0.3" ;;
  loss_audio/a06) LOSS_WEIGHT_AUDIO="0.6" ;;
  loss_audio/a09) LOSS_WEIGHT_AUDIO="0.9" ;;
  loss_audio/a12) LOSS_WEIGHT_AUDIO="1.2" ;;
  loss_audio/a15) LOSS_WEIGHT_AUDIO="1.5" ;;

  loss_proto/p00) AUDIO_PROTO_LOSS_WEIGHT="0.0" ;;
  loss_proto/p005) AUDIO_PROTO_LOSS_WEIGHT="0.05" ;;
  loss_proto/p015) AUDIO_PROTO_LOSS_WEIGHT="0.15" ;;
  loss_proto/p030) AUDIO_PROTO_LOSS_WEIGHT="0.30" ;;

  loss_decouple/d00) VCE_DECOUPLE_WEIGHT="0.0" ;;
  loss_decouple/d001) VCE_DECOUPLE_WEIGHT="0.01" ;;
  loss_decouple/d005) VCE_DECOUPLE_WEIGHT="0.05" ;;
  loss_decouple/d010) VCE_DECOUPLE_WEIGHT="0.10" ;;

  visual_frames/f2) NUM_FRAMES="2" ;;
  visual_frames/f4) NUM_FRAMES="4" ;;
  visual_frames/f6) NUM_FRAMES="6" ;;
  visual_frames/f8) NUM_FRAMES="8" ;;

  audio_clips/c10) CLIPS_PER_VIDEO="10" ;;
  audio_clips/c20) CLIPS_PER_VIDEO="20" ;;
  audio_clips/c30) CLIPS_PER_VIDEO="30" ;;

  vce_queries/q3) VCE_NUM_QUERIES="3" ;;
  vce_queries/q5) VCE_NUM_QUERIES="5" ;;
  vce_queries/q7) VCE_NUM_QUERIES="7" ;;
  vce_queries/q9) VCE_NUM_QUERIES="9" ;;

  audio_vce_queries/aq2) AUDIO_VCE_NUM_QUERIES="2" ;;
  audio_vce_queries/aq4) AUDIO_VCE_NUM_QUERIES="4" ;;
  audio_vce_queries/aq6) AUDIO_VCE_NUM_QUERIES="6" ;;
  audio_vce_queries/aq8) AUDIO_VCE_NUM_QUERIES="8" ;;

  modules/full) ;;
  modules/no_ogm) USE_OGM_V2="0"; OGM_GE_BASE_STD="0.0" ;;
  modules/no_proto) AUDIO_PROTO_LOSS_WEIGHT="0.0" ;;
  modules/no_audio_vce) USE_AUDIO_VCE="0" ;;
  modules/no_flow) FINETUNE_USE_FLOW_MASK="0" ;;
esac

resolve_stage1_visual_init
resolve_stage2_audio_init
build_stage3_flow_args

EXP_ID="stage3_sensitivity_${GROUP}_${VARIANT}_${VISUAL_INIT_TAG}_audio32"
TRAIN_NAME="Stage3_Sensitivity_${GROUP}_${VARIANT}_${VISUAL_INIT_LABEL}"
setup_experiment "${EXP_ID}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_STEPS="${FINETUNE_NUM_STEPS:-4000}"
FINAL_CKPT="${EXP_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
FINAL_LOG="${EXP_OUT_DIR}/${TRAIN_NAME}_log.log"
remember_checkpoint_state "${FINAL_CKPT}"
remove_final_checkpoint() {
  if [ -f "${FINAL_CKPT}" ]; then
    rm -f "${FINAL_CKPT}"
    echo "checkpoint_removed: ${FINAL_CKPT}"
  fi
}
trap remove_final_checkpoint EXIT

EXTRA_MODULE_ARGS=()
if [ "${USE_OGM_V2}" = "1" ]; then
  EXTRA_MODULE_ARGS+=(
    --use_ogm_v2
    --ogm_strength 0.6
    --ogm_min_scale 0.6
    --ogm_warmup_steps 400
    --ogm_ratio_threshold 2.0
    --ogm_ge_base_std "${OGM_GE_BASE_STD}"
  )
else
  EXTRA_MODULE_ARGS+=(--ogm_warmup_steps 100000)
fi
if [ "${USE_AUDIO_VCE}" = "1" ]; then
  EXTRA_MODULE_ARGS+=(
    --use_audio_vce
    --audio_vce_num_queries "${AUDIO_VCE_NUM_QUERIES}"
    --audio_vce_num_heads 8
    --audio_vce_dropout 0.1
    --audio_vce_cls_residual_weight 0.5
  )
fi

echo "sensitivity_group:   ${GROUP}"
echo "sensitivity_variant: ${VARIANT}"
echo "loss_weight_audio:   ${LOSS_WEIGHT_AUDIO}"
echo "audio_proto_weight:  ${AUDIO_PROTO_LOSS_WEIGHT}"
echo "vce_decouple_weight: ${VCE_DECOUPLE_WEIGHT}"
echo "vce_num_queries:     ${VCE_NUM_QUERIES}"
echo "audio_vce_queries:   ${AUDIO_VCE_NUM_QUERIES}"
echo "num_sampled_frames:  ${NUM_FRAMES}"
echo "clips_per_video:     ${CLIPS_PER_VIDEO}"
echo "use_audio_vce:       ${USE_AUDIO_VCE}"
echo "use_ogm_v2:          ${USE_OGM_V2}"
echo "stage3_flow_mask:    ${FINETUNE_USE_FLOW_MASK}"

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
  "${EXTRA_MODULE_ARGS[@]}" \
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
