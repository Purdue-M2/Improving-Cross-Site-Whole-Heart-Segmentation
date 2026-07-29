#!/bin/bash
#-------------------------------------------------------------------------
# Predict on a held-out test split WITH ground truth available, then print
# a per-class Dice table via inference/calc_dice.py. Use this for the
# CT AB/G (Site G) and MRI CD/E (Site E) OOD evaluations.
#
# Needs a GPU node -- run this inside an interactive/srun session, not on
# the login node. Resolves the repo root from its own location, so it can
# be launched from anywhere (safe here since it's a plain script, not
# something SLURM copies to a spool directory first).
#
# Usage:
#   DATASET_ID=009 TRAINER=nnUNetTrainerLayer2BezierDualNormCT \
#   SETUP_FILE=setup/setup_ct_abg.txt \
#   IMAGES_TS=data/ct_abg/raw/Dataset009_split1_AB_base/imagesTs \
#   LABELS_TS=data/ct_abg/raw/Dataset009_split1_AB_base/labelsTs \
#   OUTDIR=data/ct_abg/results/predictions_ct_abg \
#       bash scripts/predict_eval.sh
#-------------------------------------------------------------------------
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${DATASET_ID:?}"
: "${TRAINER:?}"
: "${SETUP_FILE:?Set via SETUP_FILE=setup/setup_ct_abg.txt (or setup_mri_cde.txt / setup_submission.txt)}"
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
