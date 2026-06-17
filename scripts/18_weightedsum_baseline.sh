#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_finetune_stage3_common.sh"

# Clean late-fusion baseline:
# - fixed-alpha weighted sum
# - no OFM
# - no extra checkpoint from the old split
# - use the current split's stage-1 / stage-2 checkpoints as inputs

VISUAL_STAGE1_VARIANT="${VISUAL_STAGE1_VARIANT:-frame}"
resolve_stage1_visual_init
resolve_stage2_audio_init

EXP_ID="stage3_weightedsum_baseline_audio32"
TRAIN_NAME="Stage3_WeightedSum_Baseline"
setup_experiment "${EXP_ID}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_FRAMES="${FINETUNE_NUM_FRAMES:-4}"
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
  --warmup_steps 200 \
  --eval_every 100 \
  --early_stop_patience 8 \
  --early_stop_min_steps 1200 \
  --weight_decay 0.01 \
  --label_smoothing 0.05 \
  --audio_mode partial \
  --vision_mode freeze \
  --audio_unfreeze_last_n_blocks 4 \
  --vision_unfreeze_last_n_layers 0 \
  --lr_head 1e-4 \
  --lr_audio 5e-6 \
  --lr_vision 1e-6 \
  --loss_weight_fused 1.0 \
  --loss_weight_vision 1.0 \
  --loss_weight_audio 0.2 \
  --fusion_dim 512 \
  --dropout 0.1 \
  --audio_logit_alpha_init 1.0 \
  --fusion_strategy fixed_alpha \
  --fusion_backprop_mode coupled \
  --best_ckpt_audio_weight 0.0 \
  --best_ckpt_metric fused_pair_acc \
  --no_save_checkpoint \
  --eval_alpha_sweep \
  --eval_alpha_candidates "0.4,0.6,0.8,1.0,1.2,1.4" \
  --vce_num_queries 5 \
  --vce_num_heads 8 \
  --vce_dropout 0.1 \
  --vce_cls_residual_weight 0.5 \
  --vce_decouple_weight 0.01 \
  --vce_decouple_start_step 800 \
  --vce_decouple_end_step 2400 \
  --clip_duration 2 \
  --clips_per_video 20 \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames "${NUM_FRAMES}" \
  --require_cuda

echo "visual_pretrain_ckpt: ${RESOLVED_VISUAL_PRETRAIN_CKPT}"
echo "audio_pretrain_ckpt:  ${RESOLVED_AUDIO_PRETRAIN_CKPT}"
echo "checkpoint: ${FINAL_CKPT}"
remove_final_checkpoint
cleanup_checkpoint_if_requested
