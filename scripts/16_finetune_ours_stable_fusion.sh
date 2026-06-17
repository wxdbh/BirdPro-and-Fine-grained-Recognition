#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_finetune_stage3_common.sh"

EXP_ID="stage3_ours_stable_fusion_audio32"
TRAIN_NAME="Stage3_Ours_Stable_Fusion"
setup_experiment "${EXP_ID}"

BATCH_SIZE="${FINETUNE_BATCH_SIZE:-4}"
EVAL_BATCH_SIZE="${FINETUNE_EVAL_BATCH_SIZE:-8}"
NUM_FRAMES="${FINETUNE_NUM_FRAMES:-4}"
NUM_STEPS="${FINETUNE_NUM_STEPS:-4000}"
VIT_BASELINE_CKPT="${VIT_BASELINE_CKPT:-${VIT_ROOT}/output_vit_video_448_v13_manifest/CUB_448_IB_SGD_Video_v13_manifest_checkpoint.pth}"
AUDIO_BASELINE_CKPT="${AUDIO_BASELINE_CKPT:-${IMAGEBIND_ROOT}/output_imagebind_audio_single/ImageBind_Audio_Single_checkpoint.pth}"

if [ ! -f "${VIT_BASELINE_CKPT}" ]; then
  echo "Missing VIT baseline checkpoint: ${VIT_BASELINE_CKPT}" >&2
  exit 1
fi
if [ ! -f "${AUDIO_BASELINE_CKPT}" ]; then
  echo "Missing audio baseline checkpoint: ${AUDIO_BASELINE_CKPT}" >&2
  exit 1
fi

FLOW_ARGS=()
if [ "${OURS_STABLE_USE_FLOW_MASK:-0}" = "1" ]; then
  build_stage3_flow_args
fi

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
  --vit_checkpoint_path "${VIT_BASELINE_CKPT}" \
  --audio_checkpoint_path "${AUDIO_BASELINE_CKPT}" \
  --init_vision_fusion_checkpoint "" \
  --init_audio_fusion_checkpoint "" \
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
  --eval_alpha_sweep \
  --eval_alpha_candidates "0.4,0.6,0.8,1.0,1.2,1.4" \
  --vce_num_queries 5 \
  --vce_num_heads 8 \
  --vce_dropout 0.1 \
  --vce_cls_residual_weight 0.5 \
  --vce_decouple_weight 0.01 \
  --vce_decouple_start_step 800 \
  --vce_decouple_end_step 2400 \
  "${FLOW_ARGS[@]}" \
  --clip_duration 2 \
  --clips_per_video 20 \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames "${NUM_FRAMES}" \
  --require_cuda

echo "vit_baseline_ckpt:   ${VIT_BASELINE_CKPT}"
echo "audio_baseline_ckpt: ${AUDIO_BASELINE_CKPT}"
echo "flow_mask_enabled:   ${OURS_STABLE_USE_FLOW_MASK:-0}"
echo "checkpoint: ${FINAL_CKPT}"
cleanup_checkpoint_if_requested
