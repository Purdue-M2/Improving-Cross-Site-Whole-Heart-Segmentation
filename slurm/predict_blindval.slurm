#!/bin/bash
#-------------------------------------------------------------------------
# Predict on the competition's blind validation set (no ground truth
# available locally -- output is what actually gets submitted). Use the
# FULL submission model (trained on all 60 CT / all 46 MRI cases, no
# holdout), not the AB/G or CD/E split models.
#
# IMPORTANT: submit this with `sbatch` from the repo root (whs_care/), e.g.
#   cd whs_care && sbatch slurm/predict_blindval.slurm ...
# All paths below are relative to $SLURM_SUBMIT_DIR -- see the note in
# slurm/train.slurm for why.
#
# Usage:
#   sbatch --export=DATASET_ID=001,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
#          SETUP_FILE=setup/setup_submission.txt,\
#          IMAGES_TS=/path/to/Dataset001_CARE_CT/imagesTs,\
#          OUTDIR=/path/to/submission_output \
#          slurm/predict_blindval.slurm
#-------------------------------------------------------------------------
#SBATCH -J whs_predict_blindval
#SBATCH -p gh                          # CHANGE
#SBATCH -A <YOUR_ALLOCATION>            # CHANGE
#SBATCH -N 1
#SBATCH --ntasks-per-node 1
#SBATCH -t 01:00:00
#SBATCH -o logs/predict_blindval_%x_%j.out
#SBATCH -e logs/predict_blindval_%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

: "${DATASET_ID:?}"
: "${TRAINER:?}"
: "${SETUP_FILE:=setup/setup_submission.txt}"
: "${IMAGES_TS:?}"
: "${OUTDIR:?}"
: "${PLANS:=totseg_nnUNetPlans}"
: "${FOLD:=0}"
: "${CHECKPOINT:=checkpoint_final.pth}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE
source "$SETUP_FILE"

mkdir -p "$OUTDIR"

nnUNetv2_predict \
    -i "$IMAGES_TS" \
    -o "$OUTDIR" \
    -d "$DATASET_ID" \
    -c 3d_fullres \
    -f "$FOLD" \
    -tr "$TRAINER" \
    -p "$PLANS" \
    -chk "$CHECKPOINT" \
    -npp 2 -nps 2

echo "Predictions written to $OUTDIR"
echo "IMPORTANT: verify label remap before submitting -- internal labels are"
echo "1-7 (Myo/LA/LV/RA/RV/AO/PA); the competition expects MM-WHS values"
echo "(205/420/500/550/600/820/850). See ../README.md for the remap table."
