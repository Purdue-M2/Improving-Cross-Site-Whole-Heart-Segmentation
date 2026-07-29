#!/bin/bash
#-------------------------------------------------------------------------
# Train nnUNetTrainerLayer2BezierDualNormCT or ...MRI on a given dataset.
# Self-resuming: if checkpoint_latest.pth already exists, continues with
# --c instead of starting fresh from pretrained weights.
#
# Needs a GPU node -- run this inside an interactive/srun session, not on
# the login node. Resolves the repo root from its own location, so it can
# be launched from anywhere (safe here since it's a plain script, not
# something SLURM copies to a spool directory first).
#
# Usage:
#   DATASET_ID=009 TRAINER=nnUNetTrainerLayer2BezierDualNormCT \
#   SETUP_FILE=setup/setup_ct_abg.txt \
#   PRETRAINED_WEIGHTS=/path/to/your/ct_cardiac_checkpoint.pth \
#       bash scripts/train.sh
#
# DATASET_ID:          009 (CT AB/G), 014 (MRI CD/E), 001 (CT submission,
#                       full 60 cases), 002 (MRI submission, full 46 cases)
# TRAINER:              nnUNetTrainerLayer2BezierDualNormCT or ...MRI
# SETUP_FILE:           setup/setup_ct_abg.txt, setup/setup_mri_cde.txt, or
#                       setup/setup_submission.txt -- must match DATASET_ID
# PRETRAINED_WEIGHTS:   only used on a fresh (non-resumed) start
#-------------------------------------------------------------------------
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${DATASET_ID:?Set via DATASET_ID=...}"
: "${TRAINER:?Set via TRAINER=...}"
: "${SETUP_FILE:?Set via SETUP_FILE=setup/setup_ct_abg.txt (or setup_mri_cde.txt / setup_submission.txt)}"
: "${PLANS:=totseg_nnUNetPlans}"
: "${FOLD:=0}"
: "${PRETRAINED_WEIGHTS:=}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE: your nnU-Net conda env
source "$SETUP_FILE"

RESULTS_DIR="$nnUNet_results/Dataset${DATASET_ID}*/${TRAINER}__${PLANS}__3d_fullres/fold_${FOLD}"
CKPT_LATEST=$(echo "$RESULTS_DIR/checkpoint_latest.pth")

echo "============================================================"
echo "Trainer   : $TRAINER"
echo "Dataset   : $DATASET_ID"
echo "Plans     : $PLANS"
echo "Fold      : $FOLD"
echo "Setup file: $SETUP_FILE"
echo "============================================================"

if [ -f "$CKPT_LATEST" ]; then
    echo "Resuming from checkpoint_latest.pth"
    nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" \
        -tr "$TRAINER" -p "$PLANS" --c
else
    echo "Starting fresh$( [ -n "$PRETRAINED_WEIGHTS" ] && echo " from $PRETRAINED_WEIGHTS" )"
    if [ -n "$PRETRAINED_WEIGHTS" ]; then
        nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" \
            -tr "$TRAINER" -p "$PLANS" -pretrained_weights "$PRETRAINED_WEIGHTS"
    else
        nnUNetv2_train "$DATASET_ID" 3d_fullres "$FOLD" \
            -tr "$TRAINER" -p "$PLANS"
    fi
fi

echo "=== $(date) | Done ==="
