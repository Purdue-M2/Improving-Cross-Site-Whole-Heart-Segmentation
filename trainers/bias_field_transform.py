"""
BiasFieldTransform3D — smooth multiplicative intensity augmentation.

Simulates scanner-induced low-frequency intensity variation (a "bias field"):
a coarse 3x3x3 random field is trilinearly upsampled to the full image size
and multiplied elementwise into the intensity volume. Used as one half of
this project's best-performing CT augmentation combo (paired with
DualNormBezierIntensityTransform3D in bezier_dualnorm_transform.py) inside
nnUNetTrainerLayer2BezierDualNorm.

Extracted from a larger internal file (new_nnUNetTrainerLayer2.py) that also
contained several ablation-only trainers (Fourier-domain augmentation,
bias-only/Fourier-only variants, etc.) not needed for this method — this
file keeps only the piece actually used.

Ablation result (CT, Site-G OOD, 20 held-out cases): BiasField alone scored
0.904 mean DSC vs 0.861 for BiasField+Fourier combined — Fourier hurt
fine-boundary structures (LA, RV) on CT, which is why the final method pairs
BiasField with the Bezier curve transform instead of Fourier.
"""
import numpy as np
import torch
from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform


class BiasFieldTransform3D(ImageOnlyTransform):
    """Multiplicative smooth random field, magnitude controls the range of
    the per-voxel multiplier (default 0.25 -> multiplier sampled in [0.75, 1.25]
    at 3x3x3 control points, then trilinearly upsampled to the image's full
    spatial size before multiplying into the intensities)."""

    def __init__(self, magnitude: float = 0.25):
        super().__init__()
        self.magnitude = magnitude

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        # Coarse random field at 3x3x3 control points, values in
        # [1 - magnitude, 1 + magnitude], upsampled to the image's own
        # spatial shape (img.shape[1:] since img is (C, ...spatial)).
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
