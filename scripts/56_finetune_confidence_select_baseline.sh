#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_stage3_fusion_baseline_common.sh"

BASELINE_KEY="confidence_select"
BASELINE_LABEL="ConfidenceSelect"
FUSION_STRATEGY="confidence_select"
UNCERTAINTY_METRIC="${UNCERTAINTY_METRIC:-entropy}"

run_stage3_fusion_baseline
