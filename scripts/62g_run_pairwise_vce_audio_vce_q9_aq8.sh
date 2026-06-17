#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bash "${SCRIPT_DIR}/62_run_pairwise_missing_sensitivity.sh" run vce_audio_vce q9 aq8
