#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_mismatch_fusion_baseline_common.sh"

# Random mismatch control: uncertainty-weighted score fusion using top-1/top-2
# margin as the uncertainty signal.

BASELINE_KEY="uncertainty_margin"
BASELINE_LABEL="UncertaintyMargin"
FUSION_STRATEGY="uncertainty_weighted"
UNCERTAINTY_METRIC="margin"

run_mismatch_fusion_baseline
