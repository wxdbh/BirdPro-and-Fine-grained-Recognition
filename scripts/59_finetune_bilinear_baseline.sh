#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_stage3_fusion_baseline_common.sh"

BASELINE_KEY="bilinear"
BASELINE_LABEL="Bilinear"
FUSION_STRATEGY="lowrank_bilinear"
EXTRA_FUSION_ARGS=(--bilinear_rank "${BILINEAR_RANK:-512}")

run_stage3_fusion_baseline
