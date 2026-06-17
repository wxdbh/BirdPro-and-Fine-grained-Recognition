#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"

EXP_ID="stage2_pretrain_audio_teacher_audio32"
TRAIN_NAME="Stage2_Audio_Teacher_Distill"
setup_experiment "${EXP_ID}"

STAGE_OUT_DIR="${WEIGHTS_A_ROOT}/${EXP_ID}"
mkdir -p "${STAGE_OUT_DIR}"

BATCH_SIZE="${AUDIO_PRETRAIN_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${AUDIO_PRETRAIN_EVAL_BATCH_SIZE:-8}"
NUM_STEPS="${AUDIO_PRETRAIN_NUM_STEPS:-6000}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${SRC_ROOT}/train_imagebind_fgclip_fusion_distill.py" \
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
  --audio_teacher_checkpoint_path "${AUDIO_TEACHER_CKPT}" \
  --audio_teacher_dropout 0.1 \
  --audio_distill_loss_weight 0.5 \
  --audio_teacher_ce_weight 0.5 \
  --audio_distill_temperature 1.0 \
  --use_audio_vce \
  --audio_vce_num_queries 4 \
  --audio_vce_num_heads 8 \
  --audio_vce_dropout 0.1 \
  --audio_vce_cls_residual_weight 0.5 \
  --audio_vce_decouple_weight 0.05 \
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
  --audio_mode partial \
  --vision_mode freeze \
  --audio_unfreeze_last_n_blocks 6 \
  --lr_head 1e-4 \
  --lr_audio 1.5e-5 \
  --lr_vision 1e-6 \
  --loss_weight_fused 0.0 \
  --loss_weight_vision 0.0 \
  --loss_weight_audio 1.0 \
  --fusion_dim 512 \
  --dropout 0.1 \
  --audio_logit_alpha_init 0.0 \
  --fusion_strategy fixed_alpha \
  --fusion_backprop_mode detached \
  --uncertainty_metric entropy \
  --uncertainty_temperature 1.0 \
  --audio_proto_loss_weight 0.0 \
  --best_ckpt_audio_weight 2.0 \
  --use_flow_spatial_mask \
  --flow_guide_root "${FLOW_GUIDE_ROOT}" \
  --flow_meta_root "${FLOW_META_ROOT}" \
  --strict_guide_alignment \
  --flow_mask_alpha 0.85 \
  --flow_mask_mode video \
  --flow_mask_gamma 1.0 \
  --flow_mask_auto_gate \
  --flow_mask_area_thresh 0.55 \
  --flow_mask_area_ratio_low 0.20 \
  --flow_mask_area_ratio_high 0.45 \
  --clip_duration 2 \
  --clips_per_video 20 \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames 4 \
  --require_cuda

echo "checkpoint: ${STAGE_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
echo "audio_student_init: ${IMAGEBIND_PRETRAINED_CKPT}"
echo "audio_teacher_ckpt: ${AUDIO_TEACHER_CKPT}"
