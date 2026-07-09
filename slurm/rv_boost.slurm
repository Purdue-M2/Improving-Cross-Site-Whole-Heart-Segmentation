#!/bin/bash
#-------------------------------------------------------------------------
# Apply the RV logit boost (../inference/infer_rv_boost.py) -- a single
# forward pass with the RV channel's logits multiplied before argmax.
# Best value found on CT Site-G OOD: boost=1.3 (RV Dice 0.769 -> 0.797).
#
# Usage:
#   sbatch --export=IMAGES_TS=/path/.../imagesTs,LABELS_TS=/path/.../labelsTs,\
#          MODEL_DIR=/path/to/results/.../nnUNetTrainerLayer2BezierDualNormCT__totseg_nnUNetPlans__3d_fullres,\
#          OUTDIR=/path/to/output,BOOST=1.3 \
#          rv_boost.slurm
#-------------------------------------------------------------------------
#SBATCH -J whs_rv_boost
#SBATCH -p gh                          # CHANGE
#SBATCH -A <YOUR_ALLOCATION>            # CHANGE
#SBATCH -N 1
#SBATCH --ntasks-per-node 1
#SBATCH -t 01:00:00
#SBATCH -o logs/rv_boost_%j.out
#SBATCH -e logs/rv_boost_%j.err

set -euo pipefail
mkdir -p logs

: "${IMAGES_TS:?}"
: "${MODEL_DIR:?}"
: "${OUTDIR:?}"
: "${LABELS_TS:=}"
: "${BOOST:=1.3}"
: "${BOOST_LABEL:=5}"   # 5 = RV_blood_cavity

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE
source "$(dirname "$0")/../setup/setup_ct_abg.txt"   # CHANGE: use setup_ct_abg.txt / setup_mri_cde.txt / setup_submission.txt depending on which model you're running inference with

ARGS=(--input "$IMAGES_TS" --outdir "$OUTDIR" --model_dir "$MODEL_DIR"
      --boost "$BOOST" --boost_label "$BOOST_LABEL")
if [ -n "$LABELS_TS" ]; then
    ARGS+=(--gt "$LABELS_TS")
fi

python3 "$(dirname "$0")/../inference/infer_rv_boost.py" "${ARGS[@]}"
