#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_mismatch_fusion_baseline_common.sh"

# Random mismatch control: choose the lower-uncertainty modality per sample
# instead of blending both logits.

BASELINE_KEY="confidence_select"
BASELINE_LABEL="ConfidenceSelect"
FUSION_STRATEGY="confidence_select"
UNCERTAINTY_METRIC="${UNCERTAINTY_METRIC:-entropy}"

run_mismatch_fusion_baseline
