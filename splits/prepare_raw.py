#!/usr/bin/env python3
"""
Convert the raw CARE-WHS 2025 challenge download into nnU-Net raw format
for both modalities, with NO holdout (all labeled cases go into imagesTr) --
this is the "full submission dataset" used to train the actual models
that get submitted to the challenge's blind validation.

Expects the raw competition download laid out as:
    <raw_data_dir>/train/A ct_train/{case}_image.nii.gz, {case}_label.nii.gz
    <raw_data_dir>/train/B ct_train/...
    <raw_data_dir>/train/G ct_train/...
    <raw_data_dir>/train/C and D mr_train/...
    <raw_data_dir>/train/E mr_train/...
    <raw_data_dir>/val/ct_val/{case}_image.nii.gz          (blind, no labels)
    <raw_data_dir>/val/mr_val/{case}_image.nii.gz           (blind, no labels)

(This is the CARE-WHS 2025 challenge's own directory layout -- adjust
FOLDER_MAP / VAL_FOLDER_MAP below if a future challenge year changes it.)

Ground-truth labels in the raw download use MM-WHS intensity values
(205, 420, 500, 550, 600, 820, 850); this script remaps them to internal
class indices 1-7 (see LABEL_REMAP) matching Myo/LA/LV/RA/RV/AO/PA.

Usage:
    export nnUNet_raw=/path/to/nnUNet_raw
    python3 prepare_raw.py --raw_data_dir /path/to/care_whs_download

After this, --dst will contain Dataset001_CARE_CT (60 cases, CT) and
Dataset002_CARE_MR (46 cases, MRI), both with an imagesTs populated with
the *unlabeled* blind validation cases (for the actual competition
submission -- these have no ground truth available locally, see
../README.md's Evaluation Gate note).
"""
import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

FOLDER_MAP = {
    "A ct_train":       ("CT",  "Dataset001_CARE_CT"),
    "B ct_train":       ("CT",  "Dataset001_CARE_CT"),
    "G ct_train":       ("CT",  "Dataset001_CARE_CT"),
    "C and D mr_train": ("MRI", "Dataset002_CARE_MR"),
    "E mr_train":       ("MRI", "Dataset002_CARE_MR"),
}

VAL_FOLDER_MAP = {
    "ct_val": "Dataset001_CARE_CT",
    "mr_val": "Dataset002_CARE_MR",
}

LABEL_REMAP = {205: 1, 420: 2, 500: 3, 550: 4, 600: 5, 820: 6, 850: 7}

DATASET_META = {
    "Dataset001_CARE_CT": {"channel_names": {"0": "CT"}},
    "Dataset002_CARE_MR": {"channel_names": {"0": "MRI"}},
}

LABELS = {
    "background": 0, "myocardium_left_ventricle": 1, "left_atrium": 2,
    "left_ventricle_blood_cavity": 3, "right_atrium": 4,
    "right_ventricle_blood_cavity": 5, "ascending_aorta": 6,
    "pulmonary_artery": 7,
}


def remap_and_save_label(src_path, dst_path):
    img = nib.load(src_path)
    arr = np.array(img.dataobj, dtype=np.int16)
    new_arr = np.zeros_like(arr)
    for old_val, new_val in LABEL_REMAP.items():
        new_arr[arr == old_val] = new_val
    nib.save(nib.Nifti1Image(new_arr, img.affine, img.header), dst_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_data_dir", type=Path, required=True,
                     help="Root of the raw CARE-WHS challenge download")
    ap.add_argument("--dst", type=Path, required=True,
                     help="Output nnU-Net raw root (i.e. your nnUNet_raw directory)")
    args = ap.parse_args()

    import shutil

    dataset_cases = {"Dataset001_CARE_CT": [], "Dataset002_CARE_MR": []}

    for folder_name, (modality, dataset_name) in FOLDER_MAP.items():
        folder = args.raw_data_dir / "train" / folder_name
        for img_path in sorted(folder.glob("*_image.nii.gz")):
            case_id = img_path.name.replace("_image.nii.gz", "")
            lbl_path = folder / f"{case_id}_label.nii.gz"
            assert lbl_path.exists(), f"Missing label for {case_id}"
            dataset_cases[dataset_name].append((case_id, img_path, lbl_path))

    for dataset_name, cases in dataset_cases.items():
        out_dir = args.dst / dataset_name
        for split in ["imagesTr", "labelsTr", "imagesTs"]:
            (out_dir / split).mkdir(parents=True, exist_ok=True)

        print(f"\n{dataset_name}: {len(cases)} train cases")
        for case_id, img_path, lbl_path in cases:
            shutil.copy(img_path, out_dir / "imagesTr" / f"{case_id}_0000.nii.gz")
            remap_and_save_label(lbl_path, out_dir / "labelsTr" / f"{case_id}.nii.gz")
            print(f"  [train] {case_id}")

        dataset_json = {
            "channel_names": DATASET_META[dataset_name]["channel_names"],
            "labels": LABELS,
            "numTraining": len(cases),
            "file_ending": ".nii.gz",
        }
        with open(out_dir / "dataset.json", "w") as f:
            json.dump(dataset_json, f, indent=2)

    val_dir = args.raw_data_dir / "val"
    for folder_name, dataset_name in VAL_FOLDER_MAP.items():
        out_dir = args.dst / dataset_name / "imagesTs"
        out_dir.mkdir(parents=True, exist_ok=True)
        for img_path in sorted((val_dir / folder_name).glob("*_image.nii.gz")):
            case_id = img_path.name.replace("_image.nii.gz", "")
            shutil.copy(img_path, out_dir / f"{case_id}_0000.nii.gz")
            print(f"  [blind val] {case_id}")

    print("\nDone. Next: transfer plans + preprocess (see ../data_split_creation.md).")


if __name__ == "__main__":
    main()
