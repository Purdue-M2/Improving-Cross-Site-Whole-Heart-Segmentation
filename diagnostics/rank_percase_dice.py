#!/usr/bin/env python3
"""
Per-case, per-label Dice CSV for the BiasField+Bezier CT model
(nnUNetTrainerLayer2BezierDualNormCT) on Site G -- our trustworthy
held-out set. Sortable by any label column to find worst cases per
structure, with special attention to RA/RV/PA (the known weak structures).

Usage:
    python3 rank_percase_dice.py \
        --pred_dir logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT \
        --gt_dir   transdata_siteAB/raw/Dataset009_split1_AB_base/labelsTs \
        --out      logs/percase_dice_bezdual.csv
"""
import argparse
import csv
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
    denom = p.sum() + g.sum()
    if denom == 0:
        return float("nan")
    return 2 * (p & g).sum() / denom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", type=Path, required=True)
    ap.add_argument("--gt_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    rows = []
    for gt_path in sorted(args.gt_dir.glob("*.nii.gz")):
        case_id = gt_path.name.replace(".nii.gz", "")
        pred_path = args.pred_dir / gt_path.name
        if not pred_path.exists():
            print(f"  MISSING prediction: {case_id}")
            continue
        gt = nib.load(gt_path).get_fdata().astype(np.int16)
        pred = nib.load(pred_path).get_fdata().astype(np.int16)

        row = {"case_id": case_id}
        dices = []
        for label, name in LABEL_NAMES.items():
            d = dice(pred, gt, label)
            row[name] = round(d, 4) if d == d else ""  # NaN -> blank
            if d == d:
                dices.append(d)
        row["mean_dice"] = round(float(np.mean(dices)), 4) if dices else ""
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        fieldnames = ["case_id"] + list(LABEL_NAMES.values()) + ["mean_dice"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: r["mean_dice"]):
            writer.writerow(row)

    print(f"Wrote {len(rows)} cases -> {args.out}")

    # Print worst 5 cases overall, and worst 5 per weak structure (RA, RV, PA)
    print("\n=== Worst 5 cases (mean Dice) ===")
    for row in sorted(rows, key=lambda r: r["mean_dice"])[:5]:
        print(f"  {row['case_id']}: mean={row['mean_dice']}")

    for label_name in ["right_atrium", "RV_blood_cavity", "pulmonary_artery"]:
        valid = [r for r in rows if r[label_name] != ""]
        print(f"\n=== Worst 5 cases for {label_name} ===")
        for row in sorted(valid, key=lambda r: r[label_name])[:5]:
            print(f"  {row['case_id']}: {label_name}={row[label_name]}  (mean={row['mean_dice']})")


if __name__ == "__main__":
    main()
