#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"

"${PYTHON_BIN}" "${SRC_ROOT}/generate_av_split_manifest.py" \
  --image_root "${IMAGE_ROOT}" \
  --audio_root "${AUDIO_ROOT}" \
  --output_csv "${AUDIO_3_2_MANIFEST}" \
  --dropped_report_csv "${AUDIO_3_2_DROPPED}" \
  --min_audio_train_groups 3 \
  --min_audio_val_groups 2 \
  --audio_val_target_groups 2
