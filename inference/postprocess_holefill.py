#!/usr/bin/env python3
"""
Per-class hole-filling post-processing (scipy.ndimage.binary_fill_holes).
Targets internal false-negative gaps/cavities inside an otherwise-correct
structure (e.g. dropout inside a blood pool). Guarded: only converts voxels
that are currently predicted BACKGROUND (class 0) -- never overwrites a
different real foreground class, avoiding collisions at true anatomical
boundaries between adjacent structures.

Usage:
    python3 postprocess_holefill.py \
        --pred_dir logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT \
        --out_dir  logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT_holefill \
        --labels 1 2 3 4 5 6 7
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


def fill_holes_per_label(vol, labels):
    out = vol.copy()
    changed_voxels = {}
    for label in labels:
        mask = out == label
        if mask.sum() == 0:
            changed_voxels[label] = 0
            continue
        filled = ndimage.binary_fill_holes(mask)
        candidate_new = filled & ~mask               # voxels the fill would add
        safe_new = candidate_new & (out == 0)         # guard: background only
        out[safe_new] = label
        changed_voxels[label] = int(safe_new.sum())
    return out, changed_voxels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--labels", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--flag_csv", type=Path, default=None,
                     help="CSV logging per-case/label voxel-count change (for >5%% flagging)")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    flag_rows = []

    for pred_path in sorted(args.pred_dir.glob("*.nii.gz")):
        img = nib.load(pred_path)
        vol = img.get_fdata().astype(np.int16)
        filled_vol, changed = fill_holes_per_label(vol, args.labels)

        nib.save(nib.Nifti1Image(filled_vol.astype(np.uint8), img.affine, img.header),
                  args.out_dir / pred_path.name)

        case_id = pred_path.name.replace(".nii.gz", "")
        for label in args.labels:
            orig_count = int((vol == label).sum())
            added = changed[label]
            pct_change = (added / orig_count * 100) if orig_count > 0 else (100.0 if added > 0 else 0.0)
            flag_rows.append({
                "case_id": case_id, "label": LABEL_NAMES[label],
                "orig_voxels": orig_count, "voxels_added": added,
                "pct_change": round(pct_change, 2),
            })
        total_added = sum(changed.values())
        print(f"  {case_id}: filled {total_added} voxels total "
              f"({ {LABEL_NAMES[l]: c for l, c in changed.items() if c > 0} })")

    if args.flag_csv:
        args.flag_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.flag_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flag_rows[0].keys()))
            writer.writeheader()
            for row in sorted(flag_rows, key=lambda r: -r["pct_change"]):
                writer.writerow(row)
        print(f"\nWrote change log -> {args.flag_csv}")

        flagged = [r for r in flag_rows if r["pct_change"] > 5.0]
        print(f"\n=== Cases with >5% volume change from hole-filling ({len(flagged)}) ===")
        for r in flagged:
            print(f"  {r['case_id']} / {r['label']}: +{r['voxels_added']} voxels "
                  f"({r['pct_change']}% of original {r['orig_voxels']})")

    print(f"\nDone -> {args.out_dir}")


if __name__ == "__main__":
    main()
