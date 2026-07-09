#!/usr/bin/env python3
"""
Create the MRI "CD/E" OOD split from the full CARE-WHS MRI dataset.

  Train (imagesTr/labelsTr): Sites C+D (Case3xxx), 20 cases
  Test  (imagesTs/labelsTs): Site E (Case5xxx), 26 cases -- held out entirely

Site is inferred from the case ID's first digit after "Case" (Case3xxx ->
C/D, Case5xxx -> E) -- this is how the CARE-WHS challenge's own case
numbering encodes site. Uses symlinks by default (cheap, no duplication of
large MRI volumes) -- pass --copy to make real file copies instead (e.g. if
you need to move this dataset to a different filesystem later).

Prerequisite: the full MRI dataset must already exist in nnU-Net raw format
at --src (see ../data_split_creation.md for how to build that from the raw
CARE-WHS competition download via prepare_raw.py).

Usage:
    python3 setup_cd_e_split.py \\
        --src  /path/to/nnUNet_raw/Dataset002_CARE_MR \\
        --dst  /path/to/nnUNet_raw/Dataset014_MR_RealCD
"""
import argparse
import json
import shutil
from pathlib import Path


def link_or_copy(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy:
        shutil.copy(src, dst)
    else:
        dst.symlink_to(src)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True,
                     help="Full MRI dataset in nnU-Net raw format (imagesTr/labelsTr present)")
    ap.add_argument("--dst", type=Path, required=True,
                     help="Output dataset directory, e.g. .../Dataset014_MR_RealCD")
    ap.add_argument("--copy", action="store_true",
                     help="Copy files instead of symlinking (default: symlink)")
    args = ap.parse_args()

    for d in ["imagesTr", "labelsTr", "imagesTs", "labelsTs"]:
        (args.dst / d).mkdir(parents=True, exist_ok=True)

    train_cases, test_cases = [], []

    for img_src in sorted((args.src / "imagesTr").glob("Case3*_0000.nii.gz")):
        case_id = img_src.name.replace("_0000.nii.gz", "")
        link_or_copy(img_src, args.dst / "imagesTr" / img_src.name, args.copy)
        link_or_copy(args.src / "labelsTr" / f"{case_id}.nii.gz",
                      args.dst / "labelsTr" / f"{case_id}.nii.gz", args.copy)
        train_cases.append(case_id)

    for img_src in sorted((args.src / "imagesTr").glob("Case5*_0000.nii.gz")):
        case_id = img_src.name.replace("_0000.nii.gz", "")
        link_or_copy(img_src, args.dst / "imagesTs" / img_src.name, args.copy)
        link_or_copy(args.src / "labelsTr" / f"{case_id}.nii.gz",
                      args.dst / "labelsTs" / f"{case_id}.nii.gz", args.copy)
        test_cases.append(case_id)

    dataset_json = {
        "channel_names": {"0": "MRI"},
        "labels": {
            "background": 0, "myocardium_left_ventricle": 1, "left_atrium": 2,
            "left_ventricle_blood_cavity": 3, "right_atrium": 4,
            "right_ventricle_blood_cavity": 5, "ascending_aorta": 6,
            "pulmonary_artery": 7,
        },
        "numTraining": len(train_cases),
        "file_ending": ".nii.gz",
        "name": args.dst.name,
        "description": f"MRI OOD split: train on Site C/D ({len(train_cases)}), test on Site E ({len(test_cases)})",
    }
    with open(args.dst / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)

    print(f"Done -> {args.dst}")
    print(f"  Train (imagesTr): {len(train_cases)} cases (Case3xxx, Sites C/D)")
    print(f"  Test  (imagesTs): {len(test_cases)} cases (Case5xxx, Site E)")


if __name__ == "__main__":
    main()
