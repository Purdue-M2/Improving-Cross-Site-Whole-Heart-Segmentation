#!/usr/bin/env python3
"""
Transfer a TotalSegmentator nnU-Net plans.json onto a CARE-WHS dataset, so
training uses the same patch size / spacing / architecture as the
pretrained checkpoint you're initializing from.

Run once per dataset, on the login node (or a short interactive job) BEFORE
preprocessing -- reads plans.json from a local pretrained-weights directory,
no internet access needed.

Usage:
    export nnUNet_preprocessed=/path/to/nnUNet_preprocessed
    python3 01_transfer_plans.py \\
        --source_plans /path/to/weights/Dataset293_TotalSegmentator_part3_cardiac_1559subj/nnUNetTrainerNoMirroring__nnUNetPlans__3d_fullres/plans.json \\
        --target_dataset Dataset009_split1_AB_base \\
        --target_plans_name totseg_nnUNetPlans

Run once per split you intend to train on (CT AB/G, MRI CD/E, full CT
submission, full MRI submission) -- each needs its own plans transfer since
each is a distinct nnU-Net "dataset" folder.
"""
import argparse
import json
import os
from pathlib import Path

SOURCE_PLANS_NAME = "nnUNetPlans"  # the plans key inside the pretrained checkpoint's plans.json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source_plans", type=Path, required=True,
                     help="plans.json from the pretrained TotalSegmentator checkpoint directory")
    ap.add_argument("--target_dataset", required=True,
                     help="Dataset folder name under nnUNet_preprocessed, e.g. Dataset009_split1_AB_base")
    ap.add_argument("--target_plans_name", default="totseg_nnUNetPlans")
    args = ap.parse_args()

    base = Path(os.environ["nnUNet_preprocessed"])
    assert args.source_plans.exists(), f"Source plans not found: {args.source_plans}"

    with open(args.source_plans) as f:
        plans = json.load(f)

    plans["dataset_name"] = args.target_dataset
    plans["plans_name"] = args.target_plans_name
    plans["image_reader_writer"] = "SimpleITKIO"  # NIfTI data

    for cfg in plans.get("configurations", {}).values():
        old_id = cfg.get("data_identifier", "")
        if old_id.startswith(SOURCE_PLANS_NAME):
            cfg["data_identifier"] = args.target_plans_name + old_id[len(SOURCE_PLANS_NAME):]
        elif old_id:
            cfg["data_identifier"] = args.target_plans_name + "_" + old_id

    out = base / args.target_dataset / (args.target_plans_name + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(plans, f, indent=2, sort_keys=False)

    print(f"Wrote {out}")
    print("Next: nnUNetv2_preprocess -d <dataset_id> -plans_name "
          f"{args.target_plans_name} -c 3d_fullres --verify_dataset_integrity")


if __name__ == "__main__":
    main()
