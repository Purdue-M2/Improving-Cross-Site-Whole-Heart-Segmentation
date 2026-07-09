"""
nnUNetTrainerLayer2BezierDualNorm -- this project's best-performing CT/MRI
trainer: nnU-Net + BiasField intensity augmentation + a monotonic Bezier-
curve intensity augmentation (Dual-Normalization variant), stacked on top
of nnU-Net's own default augmentation pipeline. No mirroring (cardiac
anatomy is asymmetric -- LV left, RV right -- so left/right flips are
anatomically wrong, not just a harmless augmentation).

Results (CT, Site-G OOD holdout, 20 cases, see ../README.md for the full
comparison table):
  - BiasField+Bezier alone:                    0.9006 mean DSC
  - + RV logit boost (1.3x) at inference:      0.9064
  - + largest-connected-component cleanup:     0.9135
  - + both combined (current best):            0.9156

Two concrete classes are provided:
  nnUNetTrainerLayer2BezierDualNormCT  -- 250 epochs, pretrained from a
      TotalSegmentator cardiac CT checkpoint (Dataset293/301-style init)
  nnUNetTrainerLayer2BezierDualNormMRI -- 300 epochs, pretrained from a
      TotalSegmentator MRI organs checkpoint (Dataset850-style init)

Usage: put this file (plus bias_field_transform.py and
bezier_dualnorm_transform.py) in a directory, then either:
  - set the nnUNet_extTrainer environment variable to that directory
    (nnU-Net will import all three top-level modules as needed -- this is
    why the imports below are flat / same-directory, not a package import), or
  - copy these three files into your own nnUNet_extTrainer directory.
"""
import torch
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from bezier_dualnorm_transform import DualNormBezierIntensityTransform3D
from bias_field_transform import BiasFieldTransform3D


class nnUNetTrainerLayer2BezierDualNorm(nnUNetTrainer):
    """Base class: adds BiasField (p=0.30) + DualNormBezier (p=0.25,
    mode='similar' -- always monotonic) on top of nnU-Net's default
    training transforms. Not used directly; see the CT/MRI subclasses
    below for the actual epoch counts / mirroring config."""

    def get_training_transforms(self, *args, **kwargs):
        base = super().get_training_transforms(*args, **kwargs)
        transforms = list(base.transforms)

        transforms.append(
            RandomTransform(
                BiasFieldTransform3D(magnitude=0.25), apply_probability=0.30
            )
        )

        transforms.append(
            RandomTransform(
                DualNormBezierIntensityTransform3D(mode='similar', lut_size=1000),
                apply_probability=0.25,
            )
        )

        return ComposeTransforms(transforms)


class nnUNetTrainerLayer2BezierDualNormCT(nnUNetTrainerLayer2BezierDualNorm):
    """CT trainer: BiasField+DualNormBezier augmentation, 250 epochs, no
    mirroring. Pretrain from a TotalSegmentator cardiac CT checkpoint via
    `-pretrained_weights` on the nnUNetv2_train command line."""

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 250

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes


class nnUNetTrainerLayer2BezierDualNormMRI(nnUNetTrainerLayer2BezierDualNorm):
    """MRI trainer: BiasField+DualNormBezier augmentation, 300 epochs, no
    mirroring. Pretrain from a TotalSegmentator MRI organs checkpoint via
    `-pretrained_weights` on the nnUNetv2_train command line."""

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes
