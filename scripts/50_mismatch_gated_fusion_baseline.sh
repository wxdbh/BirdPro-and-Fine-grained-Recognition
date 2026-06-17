#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_mismatch_fusion_baseline_common.sh"

# Random mismatch control: learned feature gate over visual/audio features.

BASELINE_KEY="gated"
BASELINE_LABEL="Gated"
FUSION_STRATEGY="gated"

run_mismatch_fusion_baseline
