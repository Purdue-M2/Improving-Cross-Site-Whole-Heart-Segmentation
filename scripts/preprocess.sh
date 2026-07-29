#!/bin/bash
#-------------------------------------------------------------------------
# Preprocess an nnU-Net dataset with a transferred TotalSegmentator plans
# file. Run scripts/01_transfer_plans.py first for this DATASET_ID.
#
# Needs a GPU node -- run this inside an interactive/srun session, not on
# the login node. Resolves the repo root from its own location, so it can
# be launched from anywhere (safe here since it's a plain script, not
# something SLURM copies to a spool directory first).
#
# Usage:
#   DATASET_ID=009 SETUP_FILE=setup/setup_ct_abg.txt \
#       bash scripts/preprocess.sh
#
# DATASET_ID: numeric nnU-Net dataset ID (009 = CT AB/G split,
#             014 = MRI CD/E split, 001/002 = full submission CT/MRI)
# SETUP_FILE: setup/setup_ct_abg.txt, setup/setup_mri_cde.txt, or
#             setup/setup_submission.txt -- must match DATASET_ID
#-------------------------------------------------------------------------
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

: "${DATASET_ID:?Set via DATASET_ID=...}"
: "${SETUP_FILE:?Set via SETUP_FILE=setup/setup_ct_abg.txt (or setup_mri_cde.txt / setup_submission.txt)}"
: "${PLANS:=totseg_nnUNetPlans}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE: your nnU-Net conda env
source "$SETUP_FILE"

echo "=== $(date) | Preprocessing Dataset${DATASET_ID} (plans=$PLANS) ==="
nnUNetv2_preprocess -d "$DATASET_ID" \
    -plans_name "$PLANS" \
    -c 3d_fullres \
    --verify_dataset_integrity \
    -np 16

echo "=== $(date) | Done ==="
