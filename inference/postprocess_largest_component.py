#!/usr/bin/env python3
"""
Keep only the largest connected component per label, per case. Zero
retraining cost -- pure post-processing on existing predictions.

Motivated by a diagnostic finding on Case7001 (BiasField+Bezier CT model,
Site G): the RA prediction had a second, spatially disjoint blob spanning
~28% of the total predicted RA volume, located far from the heart (GT there
is "background") -- entirely a false-positive connected component. Dropping
everything but the largest component per label took that case's RA Dice
from 0.7716 to 0.9183.

Usage:
    python3 postprocess_largest_component.py \
        --pred_dir logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT \
        --out_dir  logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT_lcc \
        --labels 1 2 3 4 5 6 7
"""
import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage


def keep_largest_component_per_label(vol, labels):
    out = np.zeros_like(vol)
    # background / anything not in `labels` passes through unchanged first,
    # then we overwrite with the cleaned per-label masks
    out[:] = vol
    for label in labels:
        mask = vol == label
        if mask.sum() == 0:
            continue
        labeled, n = ndimage.label(mask)
        if n <= 1:
            continue
        sizes = ndimage.sum(mask, labeled, range(1, n + 1))
        largest_id = np.argmax(sizes) + 1
        dropped = mask & (labeled != largest_id)
        out[dropped] = 0  # relabel dropped voxels as background
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7])
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for pred_path in sorted(args.pred_dir.glob("*.nii.gz")):
        img = nib.load(pred_path)
        vol = img.get_fdata().astype(np.int16)
        cleaned = keep_largest_component_per_label(vol, args.labels)
        n_dropped = int((vol != cleaned).sum())
        nib.save(nib.Nifti1Image(cleaned.astype(np.uint8), img.affine, img.header),
                  args.out_dir / pred_path.name)
        print(f"  {pred_path.name}: dropped {n_dropped} voxels from non-largest components")

    print(f"\nDone -> {args.out_dir}")


if __name__ == "__main__":
    main()
