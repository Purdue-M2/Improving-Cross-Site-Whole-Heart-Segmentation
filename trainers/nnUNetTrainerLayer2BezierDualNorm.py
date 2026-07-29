"""
Copied verbatim from the parent exploration repo's nnunet_extensions/
nnUNetTrainerLayer2BezierDualNorm.py (only the two imports below are
adapted -- from package imports to flat imports, since this file ships
standalone here rather than inside the nnunet_extensions package; see
bias_field_transform.py and bezier_dualnorm_transform.py alongside it).
Put all three files in one directory and point nnUNet_extTrainer there.

Results (CT, Site-G OOD holdout, n=20, see ../README.md for the full
comparison table, CT and MRI, per-structure and HD95):
  - BiasField+Bezier alone:                    0.9036 mean Dice
  - + largest-connected-component cleanup (current best): 0.9135 mean Dice
"""
import torch
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

from bezier_dualnorm_transform import DualNormBezierIntensityTransform3D
from bias_field_transform import BiasFieldTransform3D


class nnUNetTrainerLayer2BezierDualNorm(nnUNetTrainer):
    """Bezier (DualNorm) + bias field trainer -- the DualNorm counterpart to
    nnUNetTrainerLayer2Bezier (which uses the SLAug curve). DualNorm's
    mode='similar' curve alone (no bias field) already matched the
    BiasField-only baseline on Site-G OOD (0.9045 vs 0.904); this combo tests
    whether stacking bias field on top pushes past it, the way BiasField+GIN
    and BiasField+BoDa were tried against their solo counterparts.
    """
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
    """CT submission trainer: BiasField+DualNormBezier augmentation, 250
    epochs, no mirroring. Mirroring disabled -- cardiac anatomy is
    asymmetric (LV left, RV right). Pretrained from Dataset301
    (heart_highres_1559subj).
    """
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
    """MRI submission trainer: BiasField+DualNormBezier augmentation, 300
    epochs, no mirroring. Mirroring disabled -- cardiac anatomy is
    asymmetric. Pretrained from Dataset850 (TotalSegMRI organs).
    """
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes
