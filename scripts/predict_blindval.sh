#!/bin/bash
#-------------------------------------------------------------------------
# Predict on the competition's blind validation set (no ground truth
# available locally -- output is what actually gets submitted). Use the
# FULL submission model (trained on all 60 CT / all 46 MRI cases, no
# holdout), not the AB/G or CD/E split models.
#
# Needs a GPU node -- run this inside an interactive/srun session, not on
# the login node. Resolves the repo root from its own location, so it can
# be launched from anywhere (safe here since it's a plain script, not
# something SLURM copies to a spool directory first).
#
# Usage:
#   DATASET_ID=001 TRAINER=nnUNetTrainerLayer2BezierDualNormCT \
#   SETUP_FILE=setup/setup_submission.txt \
#   IMAGES_TS=data/submission/raw/Dataset001_CARE_CT/imagesTs \
#   OUTDIR=data/submission/results/submission_ct \
#       bash scripts/predict_blindval.sh
#-------------------------------------------------------------------------
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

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
