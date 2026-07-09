#!/bin/bash
#-------------------------------------------------------------------------
# Preprocess an nnU-Net dataset with a transferred TotalSegmentator plans
# file. Run 01_transfer_plans.py first for this DATASET_ID.
#
# Usage:
#   sbatch --export=DATASET_ID=009,PLANS=totseg_nnUNetPlans preprocess.slurm
#
# DATASET_ID: numeric nnU-Net dataset ID (009 = CT AB/G split,
#             014 = MRI CD/E split, 001/002 = full submission CT/MRI)
#-------------------------------------------------------------------------
#SBATCH -J whs_preprocess
#SBATCH -p gh                          # CHANGE: your GPU partition
#SBATCH -A <YOUR_ALLOCATION>            # CHANGE: your TACC/cluster allocation
#SBATCH -N 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 16
#SBATCH -t 01:00:00
#SBATCH -o logs/preprocess_%j.out
#SBATCH -e logs/preprocess_%j.err

set -euo pipefail
mkdir -p logs

: "${DATASET_ID:?Set via --export=DATASET_ID=...}"
: "${PLANS:=totseg_nnUNetPlans}"

source /path/to/miniconda3/etc/profile.d/conda.sh   # CHANGE
conda activate care                                  # CHANGE: your nnU-Net conda env
source "$(dirname "$0")/../setup/setup_ct_abg.txt"   # CHANGE: use setup_ct_abg.txt / setup_mri_cde.txt / setup_submission.txt depending on DATASET_ID

echo "=== $(date) | Preprocessing Dataset${DATASET_ID} (plans=$PLANS) ==="
nnUNetv2_preprocess -d "$DATASET_ID" \
    -plans_name "$PLANS" \
    -c 3d_fullres \
    --verify_dataset_integrity \
    -np 16

echo "=== $(date) | Done ==="
