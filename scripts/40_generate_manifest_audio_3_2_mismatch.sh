#!/bin/bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/project_common.sh"

"${PYTHON_BIN}" "${SRC_ROOT}/generate_av_random_mismatch_manifest.py" \
  --input_csv "${AUDIO_3_2_MANIFEST}" \
  --output_csv "${AUDIO_3_2_MISMATCH_MANIFEST}" \
  --mapping_csv "${AUDIO_3_2_MISMATCH_MAPPING}" \
  --apply_to "${MISMATCH_APPLY_TO}" \
  --seed "${MISMATCH_SEED}"

"${PYTHON_BIN}" "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/91_manifest_stats.py" \
  --manifest "${AUDIO_3_2_MISMATCH_MANIFEST}"

echo "mismatch_manifest: ${AUDIO_3_2_MISMATCH_MANIFEST}"
echo "mismatch_mapping:  ${AUDIO_3_2_MISMATCH_MAPPING}"
