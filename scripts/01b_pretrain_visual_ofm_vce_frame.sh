#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"

# Stage-1 OFM run with explicit per-frame masking. This keeps the same visual
# VCE setup as the default script but uses a dedicated experiment id so logs and
# checkpoints do not mix with older video-mask runs.
EXP_ID="stage1_pretrain_visual_ofm_vce_frame_audio32"
TRAIN_NAME="Stage1_Visual_OFM_VCE_Frame"
setup_experiment "${EXP_ID}"

STAGE_OUT_DIR="${WEIGHTS_V_ROOT}/${EXP_ID}"
mkdir -p "${STAGE_OUT_DIR}"

BATCH_SIZE="${VISUAL_PRETRAIN_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${VISUAL_PRETRAIN_EVAL_BATCH_SIZE:-8}"
NUM_FRAMES="${VISUAL_PRETRAIN_NUM_FRAMES:-4}"
NUM_STEPS="${VISUAL_PRETRAIN_NUM_STEPS:-6000}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${SRC_ROOT}/train_imagebind_fgclip_fusion_vce.py" \
  --name "${TRAIN_NAME}" \
  --image_root "${IMAGE_ROOT}" \
  --audio_root "${AUDIO_ROOT}" \
  --output_dir "${STAGE_OUT_DIR}" \
  --imagebind_root "${IMAGEBIND_ROOT}" \
  --fgclip_root "${FGCLIP_ROOT}" \
  --video_encoder_type vit \
  --vit_model_type ViT-B_16 \
  --vit_img_size 448 \
  --vit_pretrained_dir "${VIT_INIT_NPZ}" \
  --vit_checkpoint_path "" \
  --audio_checkpoint_path "" \
  --split_manifest "${AUDIO_3_2_MANIFEST}" \
  --batch_size "${BATCH_SIZE}" \
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --num_workers 8 \
  --num_steps "${NUM_STEPS}" \
  --warmup_steps 100 \
  --eval_every 100 \
  --early_stop_patience 6 \
  --early_stop_min_steps 800 \
  --weight_decay 0.01 \
  --label_smoothing 0.05 \
  --audio_mode freeze \
  --vision_mode partial \
  --vision_unfreeze_last_n_layers 6 \
  --lr_head 1e-4 \
  --lr_audio 1e-5 \
  --lr_vision 3e-6 \
  --loss_weight_fused 0.0 \
  --loss_weight_vision 1.0 \
  --loss_weight_audio 0.0 \
  --fusion_dim 512 \
  --dropout 0.1 \
  --audio_logit_alpha_init 0.0 \
  --fusion_strategy fixed_alpha \
  --fusion_backprop_mode detached \
  --uncertainty_metric entropy \
  --uncertainty_temperature 1.0 \
  --vce_num_queries 5 \
  --vce_num_heads 8 \
  --vce_dropout 0.1 \
  --vce_cls_residual_weight 0.5 \
  --vce_decouple_weight 0.05 \
  --vce_decouple_start_step 100 \
  --vce_decouple_end_step 1600 \
  --audio_proto_loss_weight 0.0 \
  --best_ckpt_audio_weight 0.0 \
  --use_flow_spatial_mask \
  --flow_guide_root "${FLOW_GUIDE_ROOT}" \
  --flow_meta_root "${FLOW_META_ROOT}" \
  --strict_guide_alignment \
  --flow_mask_alpha 0.85 \
  --flow_mask_mode frame \
  --flow_mask_gamma 1.0 \
  --flow_mask_auto_gate \
  --flow_mask_area_thresh 0.55 \
  --flow_mask_area_ratio_low 0.20 \
  --flow_mask_area_ratio_high 0.55 \
  --clip_duration 2 \
  --clips_per_video 20 \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames "${NUM_FRAMES}" \
  --require_cuda

echo "checkpoint: ${STAGE_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
echo "visual_init: ${VIT_INIT_NPZ}"
