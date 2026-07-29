#!/bin/bash
#-------------------------------------------------------------------------
# Predict on a held-out test split WITH ground truth available, then print
# a per-class Dice table via inference/calc_dice.py. Use this for the
# CT AB/G (Site G) and MRI CD/E (Site E) OOD evaluations.
#
# IMPORTANT: submit this with `sbatch` from the repo root (whs_care/), e.g.
#   cd whs_care && sbatch slurm/predict_eval.slurm ...
# All paths below are relative to $SLURM_SUBMIT_DIR (the directory you ran
# `sbatch` from) -- see the note in slurm/train.slurm for why.
#
# Usage:
#   sbatch --export=DATASET_ID=009,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
#          SETUP_FILE=setup/setup_ct_abg.txt,\
#          IMAGES_TS=/path/to/Dataset009.../imagesTs,\
#          LABELS_TS=/path/to/Dataset009.../labelsTs,\
#          OUTDIR=/path/to/output \
#          slurm/predict_eval.slurm
#-------------------------------------------------------------------------
#SBATCH -J whs_predict_eval
#SBATCH -p gh                          # CHANGE
#SBATCH -A <YOUR_ALLOCATION>            # CHANGE
#SBATCH -N 1
#SBATCH --ntasks-per-node 1
#SBATCH -t 01:00:00
#SBATCH -o logs/predict_eval_%x_%j.out
#SBATCH -e logs/predict_eval_%x_%j.err

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

: "${DATASET_ID:?}"
: "${TRAINER:?}"
: "${SETUP_FILE:?Set via --export=SETUP_FILE=setup/setup_ct_abg.txt (or setup_mri_cde.txt / setup_submission.txt)}"
: "${IMAGES_TS:?}"
: "${LABELS_TS:?}"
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

echo ""
echo "--- Dice: $TRAINER on $(basename "$IMAGES_TS") ---"
python3 inference/calc_dice.py "$OUTDIR" "$LABELS_TS"
