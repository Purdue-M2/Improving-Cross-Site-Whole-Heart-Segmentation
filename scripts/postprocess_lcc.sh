#!/bin/bash
#-------------------------------------------------------------------------
# Apply largest-connected-component cleanup
# (inference/postprocess_largest_component.py) to an existing set of
# predictions. CPU-only, fast -- runs fine directly on a login node.
#
# Run from anywhere -- this resolves the repo root from its own location
# (safe here since it's a plain script you run directly, not something
# SLURM copies to a spool directory first).
#
# Usage:
#   PRED_DIR=/path/to/predictions OUT_DIR=/path/to/cleaned \
#   LABELS_TS=/path/.../labelsTs \
#       bash scripts/postprocess_lcc.sh
#-------------------------------------------------------------------------
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${PRED_DIR:?}"
: "${OUT_DIR:?}"
: "${LABELS_TS:=}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE

python3 inference/postprocess_largest_component.py \
    --pred_dir "$PRED_DIR" --out_dir "$OUT_DIR"

if [ -n "$LABELS_TS" ]; then
    echo ""
    echo "--- Dice after LCC cleanup ---"
    python3 inference/calc_dice.py "$OUT_DIR" "$LABELS_TS"
fi
