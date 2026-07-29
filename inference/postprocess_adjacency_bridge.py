#!/usr/bin/env python3
"""
Anatomical adjacency bridging: for known-adjacent structure pairs that
aren't touching in the prediction but are within a small gap, fill ONLY
the local bridge region between them (not a global closing). If the gap
exceeds max_gap, skip -- treat it as a genuine miss, not a bridgeable gap.

Prototyped on the two weakest links: RV-RA and RV-PA (both anchored on
RV -- bridge voxels are assigned to RV, biasing toward the structure this
project has consistently found weakest).

Algorithm per pair (label_a=RV, label_b in {RA, PA}):
  1. If either mask is empty, or they already touch (1-voxel dilation of
     mask_a overlaps mask_b), skip -- nothing to bridge.
  2. Dilate both masks by ceil(max_gap/2) iterations each. If the dilated
     masks still don't overlap, the true gap exceeds max_gap -- skip
     (don't force a bridge across a real miss).
  3. Otherwise, the overlap of the two dilated masks approximates the
     midpoint bridge zone. Restrict to voxels currently predicted
     background (never overwrite a different real foreground class).
  4. Assign those bridge voxels to label_a (RV).

Usage:
    python3 postprocess_adjacency_bridge.py \
        --pred_dir logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT \
        --out_dir  logs/eval_ablation_nnUNetTrainerLayer2BezierDualNormCT_bridge \
        --max_gap 5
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

# (anchor_label, partner_label) -- bridge voxels assigned to anchor_label
BRIDGE_PAIRS = [(5, 4), (5, 7)]  # RV-RA, RV-PA


def bridge_pair(vol, anchor, partner, max_gap):
    mask_a = vol == anchor
    mask_b = vol == partner
    if mask_a.sum() == 0 or mask_b.sum() == 0:
        return vol, 0, "empty_mask"

    touch_test = ndimage.binary_dilation(mask_a, iterations=1)
    if (touch_test & mask_b).any():
        return vol, 0, "already_touching"

    half = max(1, -(-max_gap // 2))  # ceil(max_gap / 2)
    dilated_a = ndimage.binary_dilation(mask_a, iterations=half)
    dilated_b = ndimage.binary_dilation(mask_b, iterations=half)
    bridge_zone = dilated_a & dilated_b

    if not bridge_zone.any():
        return vol, 0, "gap_too_large"

    safe_bridge = bridge_zone & (vol == 0)  # never overwrite real foreground
    out = vol.copy()
    out[safe_bridge] = anchor
    return out, int(safe_bridge.sum()), "bridged"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--max_gap", type=int, default=5)
    ap.add_argument("--flag_csv", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    flag_rows = []

    for pred_path in sorted(args.pred_dir.glob("*.nii.gz")):
        img = nib.load(pred_path)
        vol = img.get_fdata().astype(np.int16)
        case_id = pred_path.name.replace(".nii.gz", "")

        case_log = []
        for anchor, partner in BRIDGE_PAIRS:
            orig_anchor_count = int((vol == anchor).sum())
            vol, added, status = bridge_pair(vol, anchor, partner, args.max_gap)
            pct_change = (added / orig_anchor_count * 100) if orig_anchor_count > 0 else 0.0
            case_log.append(f"{LABEL_NAMES[anchor]}-{LABEL_NAMES[partner]}: {status} (+{added})")
            flag_rows.append({
                "case_id": case_id,
                "pair": f"{LABEL_NAMES[anchor]}-{LABEL_NAMES[partner]}",
                "status": status, "voxels_added": added,
                "pct_change_of_anchor": round(pct_change, 2),
            })

        nib.save(nib.Nifti1Image(vol.astype(np.uint8), img.affine, img.header),
                  args.out_dir / pred_path.name)
        print(f"  {case_id}: " + " | ".join(case_log))

    if args.flag_csv:
        args.flag_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.flag_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(flag_rows[0].keys()))
            writer.writeheader()
            for row in sorted(flag_rows, key=lambda r: -r["pct_change_of_anchor"]):
                writer.writerow(row)
        print(f"\nWrote change log -> {args.flag_csv}")

        bridged = [r for r in flag_rows if r["status"] == "bridged"]
        print(f"\n=== Bridges actually applied ({len(bridged)} / {len(flag_rows)} pair-cases) ===")
        for r in bridged:
            print(f"  {r['case_id']} / {r['pair']}: +{r['voxels_added']} voxels "
                  f"({r['pct_change_of_anchor']}% of anchor structure)")

        flagged = [r for r in flag_rows if r["pct_change_of_anchor"] > 5.0]
        print(f"\n=== Cases with >5% anchor-structure volume change ({len(flagged)}) ===")
        for r in flagged:
            print(f"  {r['case_id']} / {r['pair']}: +{r['voxels_added']} voxels "
                  f"({r['pct_change_of_anchor']}%)")

    print(f"\nDone -> {args.out_dir}")


if __name__ == "__main__":
    main()
