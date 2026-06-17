#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_finetune_stage3_common.sh"

# Stage-3 as short calibration instead of long finetuning:
# - keep the current visual/audio initializers
# - shrink optimization horizon and evaluation interval
# - reduce the number of trainable backbone blocks
# - disable stage-3 flow masking by default to avoid perturbing a good init

VISUAL_STAGE1_VARIANT="${VISUAL_STAGE1_VARIANT:-frame}"
FINETUNE_USE_FLOW_MASK="${FINETUNE_USE_FLOW_MASK:-0}"

resolve_stage1_visual_init
resolve_stage2_audio_init
build_stage3_flow_args

EXP_ID="stage3_ours_shortcalib_${VISUAL_INIT_TAG}_audio32"
TRAIN_NAME="Stage3_Ours_ShortCalib_${VISUAL_INIT_LABEL}"
setup_experiment "${EXP_ID}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_FRAMES="${FINETUNE_NUM_FRAMES:-4}"
NUM_STEPS="${FINETUNE_NUM_STEPS:-1000}"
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
  --warmup_steps 80 \
  --eval_every 50 \
  --early_stop_patience 4 \
  --early_stop_min_steps 250 \
  --weight_decay 0.02 \
  --label_smoothing 0.08 \
  --audio_mode partial \
  --vision_mode partial \
  --audio_unfreeze_last_n_blocks 2 \
  --vision_unfreeze_last_n_layers 2 \
  --lr_head 4e-5 \
  --lr_audio 5e-6 \
  --lr_vision 1e-6 \
  --loss_weight_fused 1.0 \
  --loss_weight_vision 0.5 \
  --loss_weight_audio 0.3 \
  --fusion_dim 512 \
  --dropout 0.2 \
  --audio_logit_alpha_init 0.25 \
  --fusion_strategy uncertainty_weighted \
  --fusion_backprop_mode coupled \
  --uncertainty_metric entropy \
  --uncertainty_temperature 1.0 \
  --best_ckpt_audio_weight 0.0 \
  --best_ckpt_metric fused_pair_acc \
  --vce_num_queries 5 \
  --vce_num_heads 8 \
  --vce_dropout 0.15 \
  --vce_cls_residual_weight 0.6 \
  --vce_decouple_weight 0.01 \
  --vce_decouple_start_step 300 \
  --vce_decouple_end_step 800 \
  --use_audio_vce \
  --audio_vce_num_queries 4 \
  --audio_vce_num_heads 8 \
  --audio_vce_dropout 0.15 \
  --audio_vce_cls_residual_weight 0.6 \
  --audio_proto_loss_weight 0.0 \
  --ogm_warmup_steps 100000 \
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
echo "stage3_flow_mask:        ${FINETUNE_USE_FLOW_MASK}"
echo "checkpoint: ${EXP_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
cleanup_checkpoint_if_requested
