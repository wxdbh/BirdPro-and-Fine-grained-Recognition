#!/bin/bash
set -euo pipefail

# Reuse the rebalanced stage-3 recipe, but keep the current stage-1 visual
# checkpoint as the default visual initializer. This is the quickest way to
# measure whether the fusion-side redesign helps before retraining stage-1.

export VISUAL_STAGE1_VARIANT="${VISUAL_STAGE1_VARIANT:-frame}"

exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/15_finetune_ours_rebalanced.sh"
