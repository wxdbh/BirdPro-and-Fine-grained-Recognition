#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/_finetune_stage3_common.sh"

# Paper visualization wrapper for scripts/92_visualize_paper_figures_vce.py.
# Override CHECKPOINT_PATH when visualizing another trained model.

VISUAL_STAGE1_VARIANT="${VISUAL_STAGE1_VARIANT:-frame}"
resolve_stage1_visual_init
resolve_stage2_audio_init
build_stage3_flow_args

DEFAULT_TRAIN_EXP_ID="stage3_ours_main_${VISUAL_INIT_TAG}_audio32"
DEFAULT_TRAIN_NAME="Stage3_Ours_Main_${VISUAL_INIT_LABEL}"
DEFAULT_CHECKPOINT_PATH="${OUTPUT_ROOT}/${DEFAULT_TRAIN_EXP_ID}/${DEFAULT_TRAIN_NAME}_checkpoint.pth"

CHECKPOINT_PATH="${CHECKPOINT_PATH:-${DEFAULT_CHECKPOINT_PATH}}"
if [ ! -f "${CHECKPOINT_PATH}" ]; then
  echo "Checkpoint not found: ${CHECKPOINT_PATH}" >&2
  echo "Set CHECKPOINT_PATH=/path/to/your_checkpoint.pth and rerun." >&2
  exit 1
fi

EXP_ID="${VIZ_EXP_ID:-paper_visualization_${VISUAL_INIT_TAG}_audio32}"
TRAIN_NAME="${VIZ_NAME:-Paper_VCE_Visualization_${VISUAL_INIT_LABEL}}"
setup_experiment "${EXP_ID}"

MODE="${VIZ_MODE:-both}"
VIZ_SPLIT="${VIZ_SPLIT:-val}"
EVAL_BATCH_SIZE="${VIZ_EVAL_BATCH_SIZE:-8}"
NUM_WORKERS="${VIZ_NUM_WORKERS:-4}"
NUM_FRAMES="${VIZ_NUM_FRAMES:-4}"
CLIPS_PER_VIDEO="${VIZ_CLIPS_PER_VIDEO:-20}"

TSNE_STYLE="${VIZ_TSNE_STYLE:-acf_compactness}"
TSNE_SOURCES="${VIZ_TSNE_SOURCES:-all}"
TSNE_PERPLEXITY="${VIZ_TSNE_PERPLEXITY:-30}"
TSNE_PCA_DIM="${VIZ_TSNE_PCA_DIM:-50}"
MAX_SAMPLES_PER_CLASS="${VIZ_MAX_SAMPLES_PER_CLASS:-100}"
MAX_TOTAL_SAMPLES="${VIZ_MAX_TOTAL_SAMPLES:-0}"

ATTENTION_NUM_SAMPLES="${VIZ_ATTENTION_NUM_SAMPLES:-8}"
ATTENTION_FRAME_STRATEGY="${VIZ_ATTENTION_FRAME_STRATEGY:-first}"
ATTENTION_FRAME_INDEX="${VIZ_ATTENTION_FRAME_INDEX:-0}"
ATTENTION_OVERLAY_ALPHA="${VIZ_ATTENTION_OVERLAY_ALPHA:-0.78}"
ATTENTION_BASE_GAIN="${VIZ_ATTENTION_BASE_GAIN:-0.72}"
ATTENTION_GAMMA="${VIZ_ATTENTION_GAMMA:-0.75}"
ATTENTION_CMAP="${VIZ_ATTENTION_CMAP:-inferno}"

OPTIONAL_VIZ_ARGS=()
if [ "${VIZ_ATTENTION_SAVE_INDIVIDUAL:-0}" = "1" ]; then
  OPTIONAL_VIZ_ARGS+=(--attention_save_individual)
fi
if [ "${VIZ_ATTENTION_USE_AUDIO:-1}" = "1" ]; then
  OPTIONAL_VIZ_ARGS+=(--attention_use_audio)
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/92_visualize_paper_figures_vce.py" \
  --name "${TRAIN_NAME}" \
  --checkpoint_path "${CHECKPOINT_PATH}" \
  --mode "${MODE}" \
  --viz_split "${VIZ_SPLIT}" \
  --tsne_style "${TSNE_STYLE}" \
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
  --eval_batch_size "${EVAL_BATCH_SIZE}" \
  --num_workers "${NUM_WORKERS}" \
  --fusion_dim 512 \
  --dropout 0.1 \
  --audio_logit_alpha_init 0.3 \
  --fusion_strategy uncertainty_weighted \
  --fusion_backprop_mode coupled \
  --uncertainty_metric entropy \
  --uncertainty_temperature 1.0 \
  --vce_num_queries 5 \
  --vce_num_heads 8 \
  --vce_dropout 0.1 \
  --vce_cls_residual_weight 0.5 \
  --use_audio_vce \
  --audio_vce_num_queries 4 \
  --audio_vce_num_heads 8 \
  --audio_vce_dropout 0.1 \
  --audio_vce_cls_residual_weight 0.5 \
  "${FLOW_ARGS[@]}" \
  --clip_duration 2 \
  --clips_per_video "${CLIPS_PER_VIDEO}" \
  --target_length 204 \
  --min_duration_sec 1.6 \
  --frame_indices "" \
  --num_sampled_frames "${NUM_FRAMES}" \
  --tsne_sources "${TSNE_SOURCES}" \
  --tsne_perplexity "${TSNE_PERPLEXITY}" \
  --tsne_pca_dim "${TSNE_PCA_DIM}" \
  --max_samples_per_class "${MAX_SAMPLES_PER_CLASS}" \
  --max_total_samples "${MAX_TOTAL_SAMPLES}" \
  --attention_num_samples "${ATTENTION_NUM_SAMPLES}" \
  --attention_frame_strategy "${ATTENTION_FRAME_STRATEGY}" \
  --attention_frame_index "${ATTENTION_FRAME_INDEX}" \
  --attention_overlay_alpha "${ATTENTION_OVERLAY_ALPHA}" \
  --attention_base_gain "${ATTENTION_BASE_GAIN}" \
  --attention_gamma "${ATTENTION_GAMMA}" \
  --attention_cmap "${ATTENTION_CMAP}" \
  "${OPTIONAL_VIZ_ARGS[@]}" \
  --require_cuda

echo "checkpoint: ${CHECKPOINT_PATH}"
echo "figures:    ${EXP_OUT_DIR}"
