#!/bin/bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_ROOT="${PROJECT_ROOT}/src"
MANIFEST_ROOT="${BIRDPRO_MANIFEST_ROOT:-${PROJECT_ROOT}/manifests}"
OUTPUT_ROOT="${PROJECT_ROOT}/output"
LOG_ROOT="${PROJECT_ROOT}/logs"
WEIGHTS_ROOT="${PROJECT_ROOT}/weights"
WEIGHTS_V_ROOT="${WEIGHTS_ROOT}/V"
WEIGHTS_A_ROOT="${WEIGHTS_ROOT}/A"

# Historical defaults. See docs/reproduction.md for the local layout.
IMAGEBIND_ROOT="/public/home/cit_bohandeng/deeplearning/ImageBind-main"
FGCLIP_ROOT="/public/home/cit_bohandeng/deeplearning/FG-CLIP-main"
VIT_ROOT="/public/home/cit_bohandeng/deeplearning/vit_code"

PYTHON_BIN="${PYTHON_BIN:-/public/home/cit_bohandeng/.conda/envs/audio/bin/python}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

IMAGE_ROOT="/public/share/cit_ztyu/cit_bohandeng/videos"
AUDIO_ROOT="/public/share/cit_ztyu/cit_bohandeng/audio"
FLOW_GUIDE_ROOT="/public/share/cit_ztyu/cit_bohandeng/stream/flow_npy"
FLOW_META_ROOT="/public/share/cit_ztyu/cit_bohandeng/stream/flow_meta"

# Opt in before deriving weight and manifest filenames. Leave existing
# experiments untouched when no BIRDPRO_* roots are set.
if [ -n "${BIRDPRO_CODE_ROOT:-}" ]; then
  IMAGEBIND_ROOT="${BIRDPRO_CODE_ROOT}/ImageBind-main"
  FGCLIP_ROOT="${BIRDPRO_CODE_ROOT}/FG-CLIP-main"
  VIT_ROOT="${BIRDPRO_CODE_ROOT}/vit_code"
  export PYTHONPATH="${VIT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
fi
if [ -n "${BIRDPRO_DATA_ROOT:-}" ]; then
  IMAGE_ROOT="${BIRDPRO_DATA_ROOT}/videos"
  AUDIO_ROOT="${BIRDPRO_DATA_ROOT}/audio"
  FLOW_GUIDE_ROOT="${BIRDPRO_DATA_ROOT}/stream/flow_npy"
  FLOW_META_ROOT="${BIRDPRO_DATA_ROOT}/stream/flow_meta"
fi

LEGACY_MANIFEST="${MANIFEST_ROOT}/av_train_val_manifest_legacy.csv"
AUDIO_3_2_MANIFEST="${MANIFEST_ROOT}/av_train_val_manifest_audio_3_2.csv"
AUDIO_3_2_DROPPED="${MANIFEST_ROOT}/av_train_val_manifest_audio_3_2_dropped.csv"
MISMATCH_SEED="${MISMATCH_SEED:-42}"
MISMATCH_APPLY_TO="${MISMATCH_APPLY_TO:-train}"
AUDIO_3_2_MISMATCH_MANIFEST="${MANIFEST_ROOT}/av_train_val_manifest_audio_3_2_mismatch_${MISMATCH_APPLY_TO}_seed${MISMATCH_SEED}.csv"
AUDIO_3_2_MISMATCH_MAPPING="${MANIFEST_ROOT}/av_train_val_manifest_audio_3_2_mismatch_${MISMATCH_APPLY_TO}_seed${MISMATCH_SEED}_mapping.csv"

VIT_INIT_NPZ="${VIT_ROOT}/ViT-B_16.npz"
IMAGEBIND_PRETRAINED_CKPT="${IMAGEBIND_ROOT}/.checkpoints/imagebind_huge.pth"
AUDIO_TEACHER_CKPT="${IMAGEBIND_ROOT}/output_imagebind_audio_single/ImageBind_Audio_Single_checkpoint.pth"

mkdir -p "${OUTPUT_ROOT}" "${LOG_ROOT}" "${MANIFEST_ROOT}" "${WEIGHTS_V_ROOT}" "${WEIGHTS_A_ROOT}"

python_has_module() {
  local python_bin="$1"
  local module_name="$2"
  if [ ! -x "${python_bin}" ]; then
    return 1
  fi
  "${python_bin}" -c "import importlib.util as u; raise SystemExit(0 if u.find_spec('${module_name}') else 1)" >/dev/null 2>&1
}

prefer_python_with_module() {
  local module_name="$1"
  local current_python="${PYTHON_BIN}"
  if python_has_module "${current_python}" "${module_name}"; then
    echo "${current_python}"
    return 0
  fi

  local fallback_python="/public/home/cit_bohandeng/.conda/envs/img/bin/python"
  if python_has_module "${fallback_python}" "${module_name}"; then
    echo "${fallback_python}"
    return 0
  fi

  echo "${current_python}"
  return 1
}

python_has_modules() {
  local python_bin="$1"
  shift
  if [ ! -x "${python_bin}" ]; then
    return 1
  fi
  local module_name=""
  for module_name in "$@"; do
    if ! python_has_module "${python_bin}" "${module_name}"; then
      return 1
    fi
  done
  return 0
}

prefer_python_with_modules() {
  local current_python="${PYTHON_BIN}"
  if python_has_modules "${current_python}" "$@"; then
    echo "${current_python}"
    return 0
  fi

  local fallback_python="/public/home/cit_bohandeng/.conda/envs/img/bin/python"
  if python_has_modules "${fallback_python}" "$@"; then
    echo "${fallback_python}"
    return 0
  fi

  echo "${current_python}"
  return 1
}

setup_experiment() {
  local exp_id="$1"
  export EXP_ID="${exp_id}"
  export EXP_OUT_DIR="${OUTPUT_ROOT}/${exp_id}"
  export EXP_LOG_FILE="${LOG_ROOT}/${exp_id}.log"
  mkdir -p "${EXP_OUT_DIR}" "${LOG_ROOT}"
  exec > >(tee -a "${EXP_LOG_FILE}") 2>&1
  echo "============================================================"
  echo "Project:    OFM_ACAF_VCE-main"
  echo "Experiment: ${EXP_ID}"
  echo "Output dir: ${EXP_OUT_DIR}"
  echo "Log file:   ${EXP_LOG_FILE}"
  echo "Manifest:   ${AUDIO_3_2_MANIFEST}"
  echo "============================================================"
}
