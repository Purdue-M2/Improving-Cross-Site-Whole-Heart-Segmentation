#!/usr/bin/env python3
"""
Create the CT "AB/G" OOD split from the full CARE-WHS CT dataset.

  Train (imagesTr/labelsTr): Site A (Case1xxx) + Site B (Case2xxx), 40 cases
  Test  (imagesTs/labelsTs): Site G (Case7xxx), 20 cases -- held out entirely,
                             never touched during training or augmentation

This is the split used for every CT ablation/diagnostic result in this
project's README.md -- Site G is the only trustworthy held-out evaluation
target (the actual competition blind-val set has no public ground truth).

Site is inferred purely from the case ID's first digit after "Case"
(Case1xxx -> A, Case2xxx -> B, Case7xxx -> G) -- this is how the CARE-WHS
challenge's own case numbering encodes site.

Prerequisite: the full CT dataset must already exist in nnU-Net raw format
at --src (see ../data_split_creation.md for how to build that from the raw
CARE-WHS competition download via prepare_raw.py).

Usage:
    python3 setup_ab_g_split.py \\
        --src  /path/to/nnUNet_raw/Dataset001_CARE_CT \\
        --dst  /path/to/nnUNet_raw/Dataset009_split1_AB_base
"""
import argparse
import json
import shutil
from pathlib import Path


def site(case_id: str) -> str:
    return {1: "A", 2: "B", 7: "G"}[int(case_id[4])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True,
                     help="Full CT dataset in nnU-Net raw format (imagesTr/labelsTr present)")
    ap.add_argument("--dst", type=Path, required=True,
                     help="Output dataset directory, e.g. .../Dataset009_split1_AB_base")
    args = ap.parse_args()

    src_images = args.src / "imagesTr"
    src_labels = args.src / "labelsTr"
    assert src_images.is_dir(), f"Not found: {src_images}"

    all_cases = sorted(
        f.name.replace("_0000.nii.gz", "")
        for f in src_images.glob("*_0000.nii.gz")
    )
    train_cases = [c for c in all_cases if site(c) in ("A", "B")]
    test_cases = [c for c in all_cases if site(c) == "G"]

    print(f"Train (A+B): {len(train_cases)} cases "
          f"(A={sum(site(c) == 'A' for c in train_cases)}, "
          f"B={sum(site(c) == 'B' for c in train_cases)})")
    print(f"Test  (G):   {len(test_cases)} cases")

    for d in ["imagesTr", "labelsTr", "imagesTs", "labelsTs"]:
        (args.dst / d).mkdir(parents=True, exist_ok=True)

    for case in train_cases:
        shutil.copy(src_images / f"{case}_0000.nii.gz", args.dst / "imagesTr" / f"{case}_0000.nii.gz")
        shutil.copy(src_labels / f"{case}.nii.gz", args.dst / "labelsTr" / f"{case}.nii.gz")

    for case in test_cases:
        shutil.copy(src_images / f"{case}_0000.nii.gz", args.dst / "imagesTs" / f"{case}_0000.nii.gz")
        shutil.copy(src_labels / f"{case}.nii.gz", args.dst / "labelsTs" / f"{case}.nii.gz")

    dataset_json = {
        "channel_names": {"0": "CT"},
        "labels": {
            "background": 0, "Myo": 1, "LA": 2, "LV": 3,
            "RA": 4, "RV": 5, "AO": 6, "PA": 7,
        },
        "numTraining": len(train_cases),
        "file_ending": ".nii.gz",
    }
    with open(args.dst / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"\nDone -> {args.dst}")
    print("Next: run plan-transfer + preprocessing (see ../data_split_creation.md), "
          "then nnUNetv2_train against dataset ID matching this folder's name.")


if __name__ == "__main__":
    main()
