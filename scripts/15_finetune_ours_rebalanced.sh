#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_finetune_stage3_common.sh"

# Default to the refreshed stage-1 visual checkpoint. Users can still override
# VISUAL_STAGE1_VARIANT or VISUAL_PRETRAIN_CKPT from the shell.
VISUAL_STAGE1_VARIANT="${VISUAL_STAGE1_VARIANT:-softgate}"

# Keep OFM in stage-3 as a soft prior instead of a hard suppression signal.
FLOW_MASK_MODE="${FLOW_MASK_MODE:-frame}"
FLOW_MASK_ALPHA="${FLOW_MASK_ALPHA:-0.93}"
FLOW_MASK_AREA_THRESH="${FLOW_MASK_AREA_THRESH:-0.62}"
FLOW_MASK_AREA_RATIO_LOW="${FLOW_MASK_AREA_RATIO_LOW:-0.28}"
FLOW_MASK_AREA_RATIO_HIGH="${FLOW_MASK_AREA_RATIO_HIGH:-0.52}"

resolve_stage1_visual_init
resolve_stage2_audio_init
build_stage3_flow_args

EXP_ID="stage3_ours_rebalanced_${VISUAL_INIT_TAG}_audio32"
TRAIN_NAME="Stage3_Ours_Rebalanced_${VISUAL_INIT_LABEL}"
setup_experiment "${EXP_ID}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_FRAMES="${FINETUNE_NUM_FRAMES:-4}"
NUM_STEPS="${FINETUNE_NUM_STEPS:-4000}"
FINAL_CKPT="${EXP_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
remember_checkpoint_state "${FINAL_CKPT}"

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
  --warmup_steps 250 \
  --eval_every 100 \
  --early_stop_patience 8 \
  --early_stop_min_steps 1200 \
  --weight_decay 0.01 \
  --label_smoothing 0.05 \
  --audio_mode partial \
  --vision_mode partial \
  --audio_unfreeze_last_n_blocks 4 \
  --vision_unfreeze_last_n_layers 4 \
  --lr_head 8e-5 \
  --lr_audio 1.2e-5 \
  --lr_vision 3e-6 \
  --loss_weight_fused 1.0 \
  --loss_weight_vision 0.7 \
  --loss_weight_audio 0.5 \
  --fusion_dim 512 \
  --dropout 0.1 \
  --audio_logit_alpha_init 0.25 \
  --fusion_strategy uncertainty_weighted \
  --fusion_backprop_mode coupled \
  --uncertainty_metric entropy \
  --uncertainty_temperature 1.0 \
  --use_ogm_v2 \
  --ogm_strength 0.35 \
  --ogm_min_scale 0.75 \
  --ogm_warmup_steps 800 \
  --ogm_ratio_threshold 1.25 \
  --ogm_ge_base_std 0.0 \
  --audio_proto_loss_weight 0.05 \
  --audio_proto_temperature 0.12 \
  --audio_proto_momentum 0.9 \
  --audio_proto_start_step 1200 \
  --audio_proto_end_step 2600 \
  --best_ckpt_audio_weight 0.10 \
  --best_ckpt_metric fused_then_audio \
  --vce_num_queries 6 \
  --vce_num_heads 8 \
  --vce_dropout 0.1 \
  --vce_cls_residual_weight 0.6 \
  --vce_decouple_weight 0.02 \
  --vce_decouple_start_step 400 \
  --vce_decouple_end_step 2200 \
  --use_audio_vce \
  --audio_vce_num_queries 4 \
  --audio_vce_num_heads 8 \
  --audio_vce_dropout 0.1 \
  --audio_vce_cls_residual_weight 0.6 \
  "${FLOW_ARGS[@]}" \
  --clip_duration 2 \
  --clips_per_video 20 \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames "${NUM_FRAMES}" \
  --require_cuda

echo "visual_pretrain_variant: ${VISUAL_INIT_TAG}"
echo "visual_pretrain_ckpt:    ${RESOLVED_VISUAL_PRETRAIN_CKPT}"
echo "audio_pretrain_ckpt:     ${RESOLVED_AUDIO_PRETRAIN_CKPT}"
echo "checkpoint: ${EXP_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
cleanup_checkpoint_if_requested
