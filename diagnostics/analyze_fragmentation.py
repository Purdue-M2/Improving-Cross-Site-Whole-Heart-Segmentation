#!/usr/bin/env python3
"""
Categorize each (case, label) prediction by fragmentation severity:
connected-component count, and what fraction of the foreground sits
outside the largest component. Distinguishes genuine multi-component
false-positive fragmentation (the Case7001 RA pattern) from clean
single-component predictions and from trivial noise-speck cases.

Usage:
    python3 analyze_fragmentation.py \
        --pred_dir logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT \
        --gt_dir   transdata_siteAB/raw/Dataset009_split1_AB_base/labelsTs \
        --out      logs/fragmentation_report_bezdual.csv
"""
import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

LABEL_NAMES = {
    1: "myocardium_LV", 2: "left_atrium", 3: "LV_blood_cavity",
    4: "right_atrium", 5: "RV_blood_cavity", 6: "ascending_aorta",
    7: "pulmonary_artery",
}


def dice(p, g):
    denom = p.sum() + g.sum()
    return 2 * (p & g).sum() / denom if denom > 0 else float("nan")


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
            continue
        gt_vol = nib.load(gt_path).get_fdata().astype(np.int16)
        pred_vol = nib.load(pred_path).get_fdata().astype(np.int16)

        for label, name in LABEL_NAMES.items():
            mask = pred_vol == label
            gt_mask = gt_vol == label
            if mask.sum() == 0:
                continue

            labeled, n_components = ndimage.label(mask)
            sizes = ndimage.sum(mask, labeled, range(1, n_components + 1))
            largest_frac = sizes.max() / mask.sum() if n_components > 0 else 1.0
            second_largest = sorted(sizes, reverse=True)[1] if n_components > 1 else 0

            dice_before = dice(mask, gt_mask)
            if n_components > 1:
                largest_id = int(np.argmax(sizes)) + 1
                dice_after = dice(labeled == largest_id, gt_mask)
            else:
                dice_after = dice_before

            # Category
            if n_components == 1:
                category = "clean_single_component"
            elif second_largest < 0.02 * mask.sum():
                category = "trivial_noise_specks"
            else:
                category = "genuine_fragmentation"

            rows.append({
                "case_id": case_id, "label": name, "n_components": n_components,
                "largest_component_frac": round(largest_frac, 4),
                "dice_before": round(dice_before, 4) if dice_before == dice_before else "",
                "dice_after_lcc": round(dice_after, 4) if dice_after == dice_after else "",
                "dice_gain": round(dice_after - dice_before, 4) if dice_before == dice_before else "",
                "category": category,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["category"] != "genuine_fragmentation", -(r["dice_gain"] if r["dice_gain"] != "" else 0))):
            writer.writerow(row)

    print(f"Wrote {len(rows)} (case, label) rows -> {args.out}\n")

    from collections import Counter
    cat_counts = Counter(r["category"] for r in rows)
    print("=== Category counts (across all case x label pairs) ===")
    for cat, count in cat_counts.most_common():
        print(f"  {cat}: {count}")

    genuine = [r for r in rows if r["category"] == "genuine_fragmentation"]
    print(f"\n=== Genuine fragmentation cases ({len(genuine)}) sorted by Dice gain ===")
    for r in sorted(genuine, key=lambda r: -(r["dice_gain"] if r["dice_gain"] != "" else 0)):
        print(f"  {r['case_id']} / {r['label']}: {r['n_components']} components, "
              f"largest={r['largest_component_frac']*100:.1f}%, "
              f"Dice {r['dice_before']} -> {r['dice_after_lcc']} (+{r['dice_gain']})")


if __name__ == "__main__":
    main()
