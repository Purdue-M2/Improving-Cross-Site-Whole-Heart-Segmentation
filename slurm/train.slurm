#!/bin/bash
#-------------------------------------------------------------------------
# Train nnUNetTrainerLayer2BezierDualNormCT or ...MRI on a given dataset.
# Self-resuming: if checkpoint_latest.pth already exists, continues with
# --c instead of starting fresh from pretrained weights.
#
# Usage:
#   sbatch --export=DATASET_ID=009,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
#          PLANS=totseg_nnUNetPlans,PRETRAINED_WEIGHTS=/path/to/ct_pretrained.pth \
#          train.slurm
#
# DATASET_ID:          009 (CT AB/G), 014 (MRI CD/E), 001 (CT submission,
#                       full 60 cases), 002 (MRI submission, full 46 cases)
# TRAINER:              nnUNetTrainerLayer2BezierDualNormCT or ...MRI
# PRETRAINED_WEIGHTS:   only used on a fresh (non-resumed) start
#-------------------------------------------------------------------------
#SBATCH -J whs_train
#SBATCH -p gh                          # CHANGE: your GPU partition
#SBATCH -A <YOUR_ALLOCATION>            # CHANGE
#SBATCH -N 1
#SBATCH --ntasks-per-node 1
#SBATCH -t 02:00:00
#SBATCH -o logs/train_%x_%j.out
#SBATCH -e logs/train_%x_%j.err

set -euo pipefail
mkdir -p logs

: "${DATASET_ID:?Set via --export=DATASET_ID=...}"
: "${TRAINER:?Set via --export=TRAINER=...}"
: "${PLANS:=totseg_nnUNetPlans}"
: "${FOLD:=0}"
: "${PRETRAINED_WEIGHTS:=}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE
source "$(dirname "$0")/../setup/setup_ct_abg.txt"   # CHANGE: use setup_ct_abg.txt / setup_mri_cde.txt / setup_submission.txt depending on DATASET_ID

# nnUNet_extTrainer must point at the trainers/ directory in this repo so
# nnUNetTrainerLayer2BezierDualNorm{CT,MRI} can be found -- already set in
# each setup_*.txt file, or uncomment and edit the line below:
# export nnUNet_extTrainer=/path/to/whs_care/trainers

RESULTS_DIR="$nnUNet_results/Dataset${DATASET_ID}*/${TRAINER}__${PLANS}__3d_fullres/fold_${FOLD}"
CKPT_LATEST=$(echo "$RESULTS_DIR/checkpoint_latest.pth")

echo "============================================================"
echo "Trainer   : $TRAINER"
echo "Dataset   : $DATASET_ID"
echo "Plans     : $PLANS"
echo "Fold      : $FOLD"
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
