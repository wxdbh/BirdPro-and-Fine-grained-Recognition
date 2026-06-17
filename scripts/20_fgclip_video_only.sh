#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_table2_single_modal_common.sh"

EXP_ID="table2_fgclip_video_only"
TRAIN_NAME="Table2_FGCLIP_Video_Only"
setup_experiment "${EXP_ID}"

OUTPUT_DIR="${EXP_OUT_DIR}"
PROJECT_ROOT="/public/home/cit_bohandeng/deeplearning"
CLIP_CODE_ROOT="${PROJECT_ROOT}/clip_code"
FINAL_CKPT="${OUTPUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
remember_checkpoint_state "${FINAL_CKPT}"
FGCLIP_PYTHON_BIN="$(prefer_python_with_module transformers)" || true
if [ "${FGCLIP_PYTHON_BIN}" != "${PYTHON_BIN}" ]; then
  echo "[INFO] Switching FG-CLIP video-only Python to: ${FGCLIP_PYTHON_BIN}"
fi

mkdir -p "${OUTPUT_DIR}"
cd "${CLIP_CODE_ROOT}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${FGCLIP_PYTHON_BIN}" train_clip.py \
  --name "${TRAIN_NAME}" \
  --dataset "CUB_Video" \
  --data_root "/public/share/cit_ztyu/cit_bohandeng/" \
  --output_dir "${OUTPUT_DIR}" \
  --clip_model "${FGCLIP_ROOT}/weights" \
  --n_unfreeze_layers 8 \
  --pooling "attention" \
  --dropout 0.2 \
  --img_size 448 \
  --n_frames 8 \
  --use_hf_processor_video \
  --hf_max_num_patches_video 784 \
  --train_batch_size 12 \
  --eval_batch_size 12 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-5 \
  --backbone_lr_scale 0.05 \
  --weight_decay 0.1 \
  --num_steps 5000 \
  --warmup_steps 200 \
  --eval_every 200 \
  --smoothing_value 0.1 \
  --seed 42 \
  --gpu_ids "0" \
  --video_split_strategy "vit_style" \
  --video_train_ratio 0.7 \
  --video_val_ratio 0.15 \
  --video_split_seed 42

echo ""
echo "============================================================"
echo ""
grep -E "Best accuracy so far|Best Accuracy" "${OUTPUT_DIR}/${TRAIN_NAME}_log.log" | tail -n 5 || true
echo "checkpoint: ${OUTPUT_DIR}/${TRAIN_NAME}_checkpoint.pth"
cleanup_checkpoint_if_requested
echo "============================================================"
