#!/bin/bash
#-------------------------------------------------------------------------
# Predict on a held-out test split WITH ground truth available, then print
# a per-class Dice table via ../inference/calc_dice.py. Use this for the
# CT AB/G (Site G) and MRI CD/E (Site E) OOD evaluations.
#
# Usage:
#   sbatch --export=DATASET_ID=009,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
#          IMAGES_TS=/path/to/Dataset009.../imagesTs,\
#          LABELS_TS=/path/to/Dataset009.../labelsTs,\
#          OUTDIR=/path/to/output \
#          predict_eval.slurm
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
mkdir -p logs

: "${DATASET_ID:?}"
: "${TRAINER:?}"
: "${IMAGES_TS:?}"
: "${LABELS_TS:?}"
: "${OUTDIR:?}"
: "${PLANS:=totseg_nnUNetPlans}"
: "${FOLD:=0}"
: "${CHECKPOINT:=checkpoint_final.pth}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE
source "$(dirname "$0")/../setup/setup_ct_abg.txt"   # CHANGE: use setup_ct_abg.txt / setup_mri_cde.txt / setup_submission.txt depending on DATASET_ID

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
python3 "$(dirname "$0")/../inference/calc_dice.py" "$OUTDIR" "$LABELS_TS"
