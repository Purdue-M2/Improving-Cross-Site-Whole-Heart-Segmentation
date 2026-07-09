#!/bin/bash
#-------------------------------------------------------------------------
# Apply largest-connected-component cleanup (../inference/postprocess_largest_component.py)
# to an existing set of predictions. CPU-only, fast -- can also just be run
# directly on a login/interactive node without submitting a job.
#
# Usage:
#   sbatch --export=PRED_DIR=/path/to/predictions,OUT_DIR=/path/to/cleaned,\
#          LABELS_TS=/path/.../labelsTs \
#          postprocess_lcc.slurm
#-------------------------------------------------------------------------
#SBATCH -J whs_postprocess_lcc
#SBATCH -p gh                          # CHANGE (or a CPU-only partition if available)
#SBATCH -A <YOUR_ALLOCATION>            # CHANGE
#SBATCH -N 1
#SBATCH --ntasks-per-node 1
#SBATCH -t 00:20:00
#SBATCH -o logs/postprocess_lcc_%j.out
#SBATCH -e logs/postprocess_lcc_%j.err

set -euo pipefail
mkdir -p logs

: "${PRED_DIR:?}"
: "${OUT_DIR:?}"
: "${LABELS_TS:=}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE

python3 "$(dirname "$0")/../inference/postprocess_largest_component.py" \
    --pred_dir "$PRED_DIR" --out_dir "$OUT_DIR"

if [ -n "$LABELS_TS" ]; then
    echo ""
    echo "--- Dice after LCC cleanup ---"
    python3 "$(dirname "$0")/../inference/calc_dice.py" "$OUT_DIR" "$LABELS_TS"
fi
