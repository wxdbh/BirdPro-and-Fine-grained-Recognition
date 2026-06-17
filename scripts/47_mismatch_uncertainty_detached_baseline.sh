#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_mismatch_fusion_baseline_common.sh"

# Random mismatch control: entropy uncertainty-weighted fusion with detached
# fused backprop.

BASELINE_KEY="uncertainty_detached"
BASELINE_LABEL="Uncertainty_Detached"
FUSION_STRATEGY="uncertainty_weighted"
FUSION_BACKPROP_MODE="detached"
UNCERTAINTY_METRIC="entropy"

run_mismatch_fusion_baseline
