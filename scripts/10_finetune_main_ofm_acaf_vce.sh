#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"

EXP_ID="stage3_finetune_ofm_acaf_vce_audio32"
TRAIN_NAME="Stage3_OFM_ACAF_VCE_Finetune"
setup_experiment "${EXP_ID}"

VISUAL_PRETRAIN_CKPT="${VISUAL_PRETRAIN_CKPT:-${WEIGHTS_V_ROOT}/stage1_pretrain_visual_ofm_vce_audio32/Stage1_Visual_OFM_VCE_checkpoint.pth}"
AUDIO_PRETRAIN_CKPT="${AUDIO_PRETRAIN_CKPT:-${WEIGHTS_A_ROOT}/stage2_pretrain_audio_teacher_audio32/Stage2_Audio_Teacher_Distill_checkpoint.pth}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_FRAMES="${FINETUNE_NUM_FRAMES:-4}"
NUM_STEPS="${FINETUNE_NUM_STEPS:-4000}"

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
  --init_vision_fusion_checkpoint "${VISUAL_PRETRAIN_CKPT}" \
  --init_audio_fusion_checkpoint "${AUDIO_PRETRAIN_CKPT}" \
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
  --num_sampled_frames "${NUM_FRAMES}" \
  --require_cuda

echo "visual_pretrain_ckpt: ${VISUAL_PRETRAIN_CKPT}"
echo "audio_pretrain_ckpt:  ${AUDIO_PRETRAIN_CKPT}"
echo "checkpoint: ${EXP_OUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
