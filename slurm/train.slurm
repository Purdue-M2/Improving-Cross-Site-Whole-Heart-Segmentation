#!/bin/bash
#-------------------------------------------------------------------------
# Train nnUNetTrainerLayer2BezierDualNormCT or ...MRI on a given dataset.
# Self-resuming: if checkpoint_latest.pth already exists, continues with
# --c instead of starting fresh from pretrained weights.
#
# IMPORTANT: submit this with `sbatch` from the repo root (whs_care/), e.g.
#   cd whs_care && sbatch slurm/train.slurm ...
# All paths below are relative to $SLURM_SUBMIT_DIR (the directory you ran
# `sbatch` from), NOT relative to this script's own location -- SLURM
# copies the script to a spool directory before running it, so
# `$(dirname "$0")`-style tricks silently break. $SLURM_SUBMIT_DIR is set
# by SLURM to wherever you invoked sbatch, on both login and compute nodes.
#
# Usage:
#   sbatch --export=DATASET_ID=009,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
#          SETUP_FILE=setup/setup_ct_abg.txt,\
#          PRETRAINED_WEIGHTS=/path/to/ct_pretrained.pth \
#          slurm/train.slurm
#
# DATASET_ID:          009 (CT AB/G), 014 (MRI CD/E), 001 (CT submission,
#                       full 60 cases), 002 (MRI submission, full 46 cases)
# TRAINER:              nnUNetTrainerLayer2BezierDualNormCT or ...MRI
# SETUP_FILE:           setup/setup_ct_abg.txt, setup/setup_mri_cde.txt, or
#                       setup/setup_submission.txt -- must match DATASET_ID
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
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

: "${DATASET_ID:?Set via --export=DATASET_ID=...}"
: "${TRAINER:?Set via --export=TRAINER=...}"
: "${SETUP_FILE:?Set via --export=SETUP_FILE=setup/setup_ct_abg.txt (or setup_mri_cde.txt / setup_submission.txt)}"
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
