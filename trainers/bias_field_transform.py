"""
BiasFieldTransform3D — smooth multiplicative intensity augmentation.

Simulates scanner-induced low-frequency intensity variation (a "bias field"):
a coarse 3x3x3 random field is trilinearly upsampled to the full image size
and multiplied elementwise into the intensity volume. Used as one half of
this project's best-performing CT augmentation combo (paired with
DualNormBezierIntensityTransform3D in bezier_dualnorm_transform.py) inside
nnUNetTrainerLayer2BezierDualNorm.

Class body copied verbatim from the parent exploration repo's
nnunet_extensions/new_nnUNetTrainerLayer2.py, which also contained several
ablation-only trainers and transforms (Fourier-domain augmentation,
bias-only/Fourier-only variants, etc.) not needed for this method -- this
file keeps only the piece actually used.

Ablation result (CT, Site-G OOD, n=20): BiasField alone scored 0.8949 mean
Dice vs 0.861 for BiasField+Fourier combined — Fourier hurt fine-boundary
structures (LA, RV) on CT, which is why the final method pairs BiasField
with the Bezier curve transform instead of Fourier.
"""
import numpy as np
import torch
from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform


class BiasFieldTransform3D(ImageOnlyTransform):
    def __init__(self, magnitude=0.25):
        super().__init__()
        self.magnitude = magnitude

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        small_field = np.random.uniform(
            1 - self.magnitude, 1 + self.magnitude, (3, 3, 3)
        )
        from torch.nn.functional import interpolate

        full_field = interpolate(
            torch.from_numpy(small_field).float()[None, None],
            size=img.shape[1:],
            mode="trilinear",
            align_corners=True,
        )[0, 0]
        return img * full_field.to(img.device, dtype=img.dtype)
