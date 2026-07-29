#!/usr/bin/env python3
"""
Overlay PNGs (CT + GT contour + prediction contour) for the worst-performing
cases from rank_percase_dice.py's output CSV. One slice per case -- the axial
slice with the largest ground-truth area of whichever label is worst for
that case (defaults to checking RA/RV/PA first, since those are this
project's known weak structures; falls back to the case's single worst label
if none of those three are present).

Usage:
    python3 plot_worst_case_overlays.py \
        --csv logs/percase_dice_bezdual.csv \
        --img_dir transdata_siteAB/raw/Dataset009_split1_AB_base/imagesTs \
        --gt_dir  transdata_siteAB/raw/Dataset009_split1_AB_base/labelsTs \
        --pred_dir logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT \
        --out_dir logs/worst_case_overlays_bezdual \
        --n 8
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

LABEL_NAMES = {
    1: "myocardium_LV", 2: "left_atrium", 3: "LV_blood_cavity",
    4: "right_atrium", 5: "RV_blood_cavity", 6: "ascending_aorta",
    7: "pulmonary_artery",
}
NAME_TO_LABEL = {v: k for k, v in LABEL_NAMES.items()}
WEAK_STRUCTURES = ["right_atrium", "RV_blood_cavity", "pulmonary_artery"]

CT_WIN_CENTER, CT_WIN_WIDTH = 40, 400


def window_ct(vol):
    lo, hi = CT_WIN_CENTER - CT_WIN_WIDTH // 2, CT_WIN_CENTER + CT_WIN_WIDTH // 2
    return np.clip(vol, lo, hi)


def pick_worst_label(row):
    """Among this case's Dice scores, prefer a weak structure if it's
    genuinely bad (<0.8); otherwise fall back to the single worst label."""
    candidates = {k: float(v) for k, v in row.items()
                  if k in LABEL_NAMES.values() and v not in ("", None)}
    if not candidates:
        return None
    for name in WEAK_STRUCTURES:
        if name in candidates and candidates[name] < 0.8:
            return name
    return min(candidates, key=candidates.get)


def pick_best_slice(gt_vol, label_idx):
    """Axial slice (z) with the largest GT area for this label."""
    areas = (gt_vol == label_idx).sum(axis=(0, 1))
    if areas.max() == 0:
        return gt_vol.shape[2] // 2
    return int(np.argmax(areas))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, required=True)
    ap.add_argument("--img_dir", type=Path, required=True)
    ap.add_argument("--gt_dir", type=Path, required=True)
    ap.add_argument("--pred_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.csv) as f:
        rows = list(csv.DictReader(f))
    worst_rows = rows[:args.n]  # CSV already sorted ascending by mean_dice

    for row in worst_rows:
        case_id = row["case_id"]
        worst_label_name = pick_worst_label(row)
        if worst_label_name is None:
            continue
        label_idx = NAME_TO_LABEL[worst_label_name]

        ct = nib.load(args.img_dir / f"{case_id}_0000.nii.gz").get_fdata()
        gt = nib.load(args.gt_dir / f"{case_id}.nii.gz").get_fdata().astype(np.int16)
        pred = nib.load(args.pred_dir / f"{case_id}.nii.gz").get_fdata().astype(np.int16)

        z = pick_best_slice(gt, label_idx)
        ct_slice = window_ct(ct[:, :, z])
        gt_mask = gt[:, :, z] == label_idx
        pred_mask = pred[:, :, z] == label_idx

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for ax in axes:
            ax.imshow(ct_slice.T, cmap="gray", origin="lower")
            ax.axis("off")

        axes[0].set_title(f"{case_id}  z={z}\nCT (windowed)")

        axes[1].imshow(np.ma.masked_where(~gt_mask.T, gt_mask.T),
                       cmap="Greens", alpha=0.6, origin="lower")
        axes[1].set_title(f"GT: {worst_label_name}  (Dice={row[worst_label_name]})")

        axes[2].imshow(np.ma.masked_where(~pred_mask.T, pred_mask.T),
                       cmap="Reds", alpha=0.6, origin="lower")
        axes[2].contour(gt_mask.T, colors="lime", linewidths=1.0, origin="lower")
        axes[2].set_title(f"Prediction (red) vs GT contour (green)")

        out_path = args.out_dir / f"{case_id}_{worst_label_name}.png"
        fig.suptitle(f"mean_dice={row['mean_dice']}")
        fig.tight_layout()
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f"  saved {out_path}")

    print(f"\nDone -> {args.out_dir}")


if __name__ == "__main__":
    main()
