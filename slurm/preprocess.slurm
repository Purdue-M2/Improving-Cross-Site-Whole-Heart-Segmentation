#!/bin/bash
#-------------------------------------------------------------------------
# Preprocess an nnU-Net dataset with a transferred TotalSegmentator plans
# file. Run 01_transfer_plans.py first for this DATASET_ID.
#
# IMPORTANT: submit this with `sbatch` from the repo root (whs_care/), e.g.
#   cd whs_care && sbatch slurm/preprocess.slurm ...
# All paths below are relative to $SLURM_SUBMIT_DIR (the directory you ran
# `sbatch` from) -- SLURM copies the script to a spool directory before
# running it, so `$(dirname "$0")`-style tricks silently resolve to the
# wrong place. $SLURM_SUBMIT_DIR is set by SLURM itself, on both login and
# compute nodes.
#
# Usage:
#   sbatch --export=DATASET_ID=009,SETUP_FILE=setup/setup_ct_abg.txt \
#          slurm/preprocess.slurm
#
# DATASET_ID: numeric nnU-Net dataset ID (009 = CT AB/G split,
#             014 = MRI CD/E split, 001/002 = full submission CT/MRI)
# SETUP_FILE: setup/setup_ct_abg.txt, setup/setup_mri_cde.txt, or
#             setup/setup_submission.txt -- must match DATASET_ID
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
cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

: "${DATASET_ID:?Set via --export=DATASET_ID=...}"
: "${SETUP_FILE:?Set via --export=SETUP_FILE=setup/setup_ct_abg.txt (or setup_mri_cde.txt / setup_submission.txt)}"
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
