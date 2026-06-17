#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$(cd "${SCRIPT_DIR}/.." && pwd)/project_common.sh"
source "${SCRIPT_DIR}/_finetune_stage3_common.sh"
source "${SCRIPT_DIR}/_table2_single_modal_common.sh"
source "${SCRIPT_DIR}/_mismatch_fusion_baseline_common.sh"

# Random mismatch control: lightweight cross-modal attention over visual/audio
# feature tokens.

BASELINE_KEY="crossattn"
BASELINE_LABEL="CrossAttn"
FUSION_STRATEGY="cross_attn"
EXTRA_FUSION_ARGS=(--fusion_attention_heads 8)

run_mismatch_fusion_baseline
