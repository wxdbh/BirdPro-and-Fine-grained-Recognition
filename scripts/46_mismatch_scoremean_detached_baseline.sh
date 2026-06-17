#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_mismatch_fusion_baseline_common.sh"

# Random mismatch control: score-mean fusion with fused loss detached from
# single-modality branches.

BASELINE_KEY="scoremean_detached"
BASELINE_LABEL="ScoreMean_Detached"
FUSION_STRATEGY="score_mean"
FUSION_BACKPROP_MODE="detached"

run_mismatch_fusion_baseline
