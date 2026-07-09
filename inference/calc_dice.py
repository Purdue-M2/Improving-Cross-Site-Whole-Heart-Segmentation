#!/usr/bin/env python3
"""Calculate per-class Dice scores between predicted and ground-truth segmentations.

Usage:
    python3 calc_dice.py <pred_dir> <gt_dir> [--labels 1 2 3 4 5 6 7]
"""
import argparse
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

LABEL_NAMES = {
    1: "myocardium_LV",
    2: "left_atrium",
    3: "LV_blood_cavity",
    4: "right_atrium",
    5: "RV_blood_cavity",
    6: "ascending_aorta",
    7: "pulmonary_artery",
}


def dice(pred, gt, label):
    p = pred == label
    g = gt == label
    intersection = (p & g).sum()
    denom = p.sum() + g.sum()
    if denom == 0:
        return float("nan")
    return 2 * intersection / denom


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pred_dir", type=Path)
    parser.add_argument("gt_dir", type=Path)
    parser.add_argument("--labels", nargs="+", type=int,
                        default=list(LABEL_NAMES.keys()))
    args = parser.parse_args()

    pred_files = sorted(args.pred_dir.glob("*.nii.gz"))
    if not pred_files:
        sys.exit(f"No predictions found in {args.pred_dir}")

    per_class = {l: [] for l in args.labels}
    missing = []

    for pred_path in pred_files:
        case_id = pred_path.name.replace(".nii.gz", "")
        gt_path = args.gt_dir / pred_path.name
        if not gt_path.exists():
            missing.append(case_id)
            continue

        pred = np.asarray(nib.load(pred_path).dataobj, dtype=np.int16)
        gt   = np.asarray(nib.load(gt_path).dataobj,   dtype=np.int16)

        for label in args.labels:
            per_class[label].append(dice(pred, gt, label))

    if missing:
        print(f"Warning: no GT found for {missing}")

    n = len(pred_files) - len(missing)
    print(f"\nDice scores over {n} cases\n{'='*52}")
    print(f"{'Label':<30} {'Mean':>8} {'Std':>8}")
    print("-" * 52)

    mean_dices = []
    for label in args.labels:
        vals = [v for v in per_class[label] if not np.isnan(v)]
        if not vals:
            continue
        m, s = np.mean(vals), np.std(vals)
        mean_dices.append(m)
        name = LABEL_NAMES.get(label, f"label_{label}")
        print(f"  {name:<28} {m:>8.4f} {s:>8.4f}")

    print("-" * 52)
    print(f"  {'Mean Dice':<28} {np.mean(mean_dices):>8.4f}")


if __name__ == "__main__":
    main()
