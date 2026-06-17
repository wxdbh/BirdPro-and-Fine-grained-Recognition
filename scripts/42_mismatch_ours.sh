#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"

# Random mismatch control: full model with OFM + ACAF.
# By default, only train audio labels are shuffled across classes, while val
# remains clean. Override with MISMATCH_APPLY_TO=val/both if needed.

if [ ! -f "${AUDIO_3_2_MISMATCH_MANIFEST}" ]; then
  bash "${SCRIPT_DIR}/40_generate_manifest_audio_3_2_mismatch.sh"
fi

VISUAL_STAGE1_VARIANT="${VISUAL_STAGE1_VARIANT:-frame}"
FINETUNE_USE_FLOW_MASK=1
FLOW_MASK_MODE="${FLOW_MASK_MODE:-frame}"

resolve_stage1_visual_init
resolve_stage2_audio_init
build_stage3_flow_args

EXP_ID="mismatch_ours_${VISUAL_INIT_TAG}_audio32_${MISMATCH_APPLY_TO}_seed${MISMATCH_SEED}"
TRAIN_NAME="Mismatch_Ours_${VISUAL_INIT_LABEL}_${MISMATCH_APPLY_TO}_Seed${MISMATCH_SEED}"
setup_experiment "${EXP_ID}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_FRAMES="${FINETUNE_NUM_FRAMES:-4}"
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
  --split_manifest "${AUDIO_3_2_MISMATCH_MANIFEST}" \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --num_workers 8 \
  --num_steps "${NUM_STEPS}" \
  --warmup_steps 200 \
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
  --loss_weight_vision 0.3 \
  --loss_weight_audio 1.2 \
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
  --audio_proto_loss_weight 0.15 \
  --audio_proto_temperature 0.12 \
  --audio_proto_momentum 0.9 \
  --audio_proto_start_step 500 \
  --audio_proto_end_step 1800 \
  --best_ckpt_audio_weight 0.55 \
  --best_ckpt_metric fused_pair_acc \
  --vce_num_queries 5 \
  --vce_num_heads 8 \
  --vce_dropout 0.1 \
  --vce_cls_residual_weight 0.5 \
  --vce_decouple_weight 0.05 \
  --vce_decouple_start_step 100 \
  --vce_decouple_end_step 800 \
  --use_audio_vce \
  --audio_vce_num_queries 4 \
  --audio_vce_num_heads 8 \
  --audio_vce_dropout 0.1 \
  --audio_vce_cls_residual_weight 0.5 \
  "${FLOW_ARGS[@]}" \
  --clip_duration 2 \
  --clips_per_video 20 \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames "${NUM_FRAMES}" \
  --require_cuda

echo ""
echo "============================================================"
echo ""
echo "mismatch_manifest: ${AUDIO_3_2_MISMATCH_MANIFEST}"
print_av_metrics_at_best_step "${FINAL_LOG}"
echo "log: ${FINAL_LOG}"
cleanup_checkpoint_if_requested
echo "============================================================"
