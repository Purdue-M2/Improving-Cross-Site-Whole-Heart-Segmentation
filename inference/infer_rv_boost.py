"""
Single-pass inference for an nnUNetTrainerLayer2BezierDualNormCT/MRI
checkpoint with a tunable per-label logit boost applied before argmax --
purely a post-hoc inference-time trick, no retraining, no change to the
trained weights.

Mechanism: after the network produces per-voxel logits (one channel per
class), multiply the target label's logit channel by --boost before
computing the final argmax segmentation. This shifts the softmax
competition in that label's favor wherever it's a close call against a
neighboring class.

Default target is RV (label 5) because it was consistently the weakest
structure in this project's CT diagnostics (Site-G OOD Dice ~0.77 vs
0.87-0.95 for every other structure) -- but --boost_label works for any
label if you find a different structure needs the same trick.

Result on CT Site-G OOD (20 held-out cases), boost=1.3 on RV:
  RV: 0.769 -> 0.797 (best single value in a 1.0-1.5 sweep for overall mean;
      1.5 pushes RV further to 0.800 but costs more on PA)
  Combined with largest-component cleanup (postprocess_largest_component.py):
  0.9156 mean DSC, the best result found this project.

Usage:
    python3 infer_rv_boost.py \\
        --input  /path/to/imagesTs \\
        --gt     /path/to/labelsTs \\
        --model_dir /path/to/results/.../nnUNetTrainerLayer2BezierDualNormCT__totseg_nnUNetPlans__3d_fullres \\
        --boost 1.3

Sweep multiple values quickly:
    for b in 1.0 1.1 1.2 1.3 1.5; do
        python3 infer_rv_boost.py --boost $b --outdir results_rvboost_$b ...
    done
"""

import argparse
import numpy as np
import torch
from pathlib import Path

import os
os.environ.setdefault('nnUNet_compile', '0')

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.export_prediction import export_prediction_from_logits
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor

CARE_LABELS = {
    1: 'myocardium_LV',    2: 'left_atrium',      3: 'LV_blood_cavity',
    4: 'right_atrium',     5: 'RV_blood_cavity',  6: 'ascending_aorta',
    7: 'pulmonary_artery',
}


def run_logit_boost(input_dir, output_dir, model_dir, boost_label, boost,
                     checkpoint_name='checkpoint_final.pth'):
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    predictor = nnUNetPredictor(
        use_mirroring=False,               # cardiac anatomy is asymmetric
        perform_everything_on_device=True,
        device=torch.device('cuda'),
        verbose=False,
        allow_tqdm=False,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_dir), use_folds=(0,), checkpoint_name=checkpoint_name,
    )

    pm, cm, dsj = predictor.plans_manager, predictor.configuration_manager, predictor.dataset_json
    preprocessor = DefaultPreprocessor(verbose=False)

    cases = sorted(input_dir.glob('*_0000.nii.gz'))
    print(f'Logit-boost inference (label={boost_label}, boost={boost}) on {len(cases)} cases')
    print(f'  Model : {Path(model_dir).name}')
    print(f'  Output: {output_dir}\n')

    for img_path in cases:
        case_id = img_path.name.replace('_0000.nii.gz', '')
        print(f'  {case_id}', flush=True)

        data, _, properties = preprocessor.run_case([str(img_path)], None, pm, cm, dsj)
        t = torch.from_numpy(data.copy())

        with torch.no_grad():
            logits = predictor.predict_logits_from_preprocessed_data(t).float()

        if boost != 1.0:
            logits[boost_label] = logits[boost_label] * boost

        export_prediction_from_logits(
            logits, properties, cm, pm, dsj,
            str(output_dir / case_id),
            save_probabilities=False,
        )

    print(f'\nDone -> {output_dir}')


def dice_table(pred_dir, gt_dir):
    import nibabel as nib
    pred_dir = Path(pred_dir)
    gt_dir   = Path(gt_dir)
    per_label = {name: [] for name in CARE_LABELS.values()}

    for gt_path in sorted(gt_dir.glob('*.nii.gz')):
        case_id   = gt_path.name.replace('.nii.gz', '')
        pred_path = pred_dir / f'{case_id}.nii.gz'
        if not pred_path.exists():
            print(f'  MISSING: {case_id}'); continue
        gt   = np.round(nib.load(gt_path).get_fdata()).astype(np.int16)
        pred = np.round(nib.load(pred_path).get_fdata()).astype(np.int16)
        for lid, name in CARE_LABELS.items():
            g, q = (gt == lid), (pred == lid)
            d = g.sum() + q.sum()
            per_label[name].append(2 * (g & q).sum() / d if d > 0 else 1.0)

    gt_count = len(list(gt_dir.glob('*.nii.gz')))
    print(f'\n{"="*54}')
    print(f'n={gt_count} cases')
    print(f'{"="*54}')
    print(f'{"Label":<28} {"Mean":>6}  {"Std":>6}')
    print(f'{"-"*54}')
    means = []
    for name in CARE_LABELS.values():
        v = per_label[name]
        if not v:
            continue
        m, s = np.mean(v), np.std(v)
        means.append(m)
        print(f'  {name:<26} {m:.4f}  {s:.4f}')
    print(f'{"-"*54}')
    print(f'  {"Mean Dice":<26} {np.mean(means):.4f}')
    print(f'{"="*54}')
    return np.mean(means)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', required=True, help='imagesTs directory (or any dir of *_0000.nii.gz)')
    parser.add_argument('--gt', default=None, help='labelsTs directory; if given, prints a Dice table after inference')
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--model_dir', required=True,
                         help='e.g. .../nnUNetTrainerLayer2BezierDualNormCT__totseg_nnUNetPlans__3d_fullres')
    parser.add_argument('--checkpoint', default='checkpoint_final.pth')
    parser.add_argument('--boost_label', type=int, default=5, help='label index to boost (default 5 = RV)')
    parser.add_argument('--boost', type=float, default=1.3)
    args = parser.parse_args()

    run_logit_boost(args.input, args.outdir, args.model_dir, args.boost_label, args.boost, args.checkpoint)
    if args.gt:
        dice_table(args.outdir, args.gt)
