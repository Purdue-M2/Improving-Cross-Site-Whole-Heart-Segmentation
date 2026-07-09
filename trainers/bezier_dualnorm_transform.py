"""
Monotonic Bezier-curve intensity augmentation, ported for nnUNetv2 / batchgeneratorsv2.

This is the Dual-Normalization-derived implementation -- the one used by
this project's best-performing method, paired with BiasFieldTransform3D
(bias_field_transform.py) inside nnUNetTrainerLayer2BezierDualNorm. An
independently-ported SLAug variant with a different curve construction was
also explored (see the parent project's BEZIER_README.md for the full
side-by-side comparison) but is not part of this method -- not included here.

Source: nonlinear_transformation() / bezier_curve() in bezier_curve.py of
github.com/zzzqzhou/Dual-Normalization (Zhou et al., "Generalizable
Cross-modality Medical Image Segmentation via Style Augmentation and Dual
Normalization", CVPR 2022, https://arxiv.org/abs/2112.11177), identical to
utils/bezier_curve.py in the same repo. Note this is the *standalone*
function, not the one actually called from anywhere in the repo -- the only
caller, preprocess_func.py, defines its own local nonlinear_transformation()
that passes 4 collinear control points and degenerates to the identity map.
This port implements the standalone bezier_curve.py version faithfully,
since it is the one that matches the paper's description of the augmentation
and is presumably what was intended to be used.

```python
# original (bezier_curve.py):
def nonlinear_transformation(x, prob=0.5):
    if random.random() >= prob:
        return x
    points = [[0, 0], [random.random(), random.random()],
              [random.random(), random.random()], [1, 1]]
    xvals, yvals = bezier_curve(points, nTimes=100000)
    if random.random() < 0.5:
        xvals = np.sort(xvals)               # "dissimilar": can invert
    else:
        xvals, yvals = np.sort(xvals), np.sort(yvals)  # "similar": monotonic
    return np.interp(x, xvals, yvals)
```

Two things distinguish this from SLAug's version (bezier_slaug_transform.py):

1. **Fixed [0, 1] endpoints, not the data's own min/max.** DualNorm's control
   points are literally `[0, 0]` and `[1, 1]` -- it assumes the input has
   already been normalized to [0, 1] upstream (its preprocessing pipeline
   does `2*(x-min)/(max-min)-1` then rescales). SLAug instead reads
   `inputs.min()`/`inputs.max()` and uses those as the endpoints. This port
   follows DualNorm's convention (fixed unit-interval endpoints) since that
   is what makes this repo's version distinct -- it means the *entire*
   curve, endpoints included, is randomized relative to the data range,
   whereas SLAug always preserves the exact input min/max. To use this with
   nnU-Net's arbitrary-range patches, this port min-max normalizes to [0, 1]
   internally before applying the curve and rescales back after (see
   deviations below) -- the curve math itself still runs on a fixed
   `[0, 1] -> [0, 1]` domain as in the original.
2. **A source-similar / source-dissimilar split via an inversion mode.**
   DualNorm's `random.random() < 0.5` branch decides whether to sort only
   `xvals` (leaving `yvals` in whatever order the raw curve produced them --
   not necessarily monotonic, and can look like an intensity inversion) or
   to sort both `xvals` and `yvals` independently by value (which, as in
   SLAug, guarantees a non-decreasing map). This maps directly onto the
   paper's "source-similar" (mild, monotonic) vs. "source-dissimilar"
   (aggressive, can invert contrast) augmentation split described in the
   CVPR 2022 paper. SLAug's Global_Location_Scale_Augmentation always uses
   the monotonic branch; only its class-mask-dependent Local variant (not
   ported anywhere in this project) exposes the inversion option.

Because this project's stated brief is monotonic-only, global augmentation
(bright structures must stay brighter than dark ones -- see
BEZIER_README.md), this port defaults `mode='similar'` (always monotonic)
but exposes `mode='dissimilar'` and `mode='random'` so the inversion
behavior described in the paper is available and testable, rather than
silently discarded.

Deviations from the DualNorm repo, and why:
- The repo's own `prob` parameter (chance of returning the input unchanged)
  is dropped here -- nnU-Net's `RandomTransform` wrapper already handles
  apply-probability at the trainer level (see nnUNetTrainerLayer2Bezier.py),
  so having a second, independent skip-probability inside the transform
  itself would be redundant and would silently halve the effective apply
  rate if both defaulted to 0.5.
- The repo assumes input is already in [0, 1] (a precomputed, offline
  normalization step). This port normalizes to [0, 1] internally per
  channel (`(x - min) / (max - min)`) before applying the curve and rescales
  back to the channel's original range afterward, so it works directly on
  nnU-Net's already-intensity-normalized (z-scored or CT-clipped-and-scaled)
  patches without requiring a separate upstream normalization step.
- The repo precomputes nothing -- `bezier_curve()` reconstructs the
  Bernstein polynomial array (`bernstein_poly`) from scratch on every call.
  This port precomputes it once in `__init__` (same optimization applied in
  bezier_slaug_transform.py), since `lut_size` is fixed per instance.
- The repo hardcodes `nTimes=100000`. This port exposes it as `lut_size`
  (default 1000) for the same reason as the SLAug port: plenty of resolution
  for the actual intensity levels involved, far cheaper per call.
- The repo's `mode='dissimilar'` branch (sort xvals only) can occasionally
  produce a lookup table with duplicate leading/trailing values (multiple
  x's about the same); like the original, this port relies on np.interp's
  standard handling (returns the first matching y) rather than adding
  extra logic -- any resulting instability is inherent to the algorithm, not
  introduced by the port.
"""
import numpy as np
import torch
from scipy.special import comb

from batchgeneratorsv2.transforms.base.basic_transform import ImageOnlyTransform


class DualNormBezierIntensityTransform3D(ImageOnlyTransform):
    """
    Bezier curve intensity augmentation, faithfully following DualNorm's
    bezier_curve.py::nonlinear_transformation, including its source-similar
    (monotonic) / source-dissimilar (can invert) split.

    Args:
        mode: 'similar' (repo default branch, always monotonic -- sorts both
            xvals and yvals independently by value before building the
            lookup table), 'dissimilar' (repo's other branch -- sorts only
            xvals, so yvals can come out non-monotonic/inverted), or
            'random' (50/50 between the two, matching the repo's own
            `random.random() < 0.5` coin flip).
        lut_size: number of samples along the curve parameter used to build
            the interpolation lookup table (repo default: 100000; reduced
            here -- see module docstring).

    Note: `mode='dissimilar'` or `'random'` can break the monotonic,
    ordering-preserving guarantee this project otherwise relies on (see
    BEZIER_README.md) -- use `mode='similar'` (the default) unless you
    specifically want to reproduce DualNorm's more aggressive, potentially
    contrast-inverting augmentation.
    """

    def __init__(self, mode: str = 'similar', lut_size: int = 1000):
        super().__init__()
        assert mode in ('similar', 'dissimilar', 'random')
        self.mode = mode
        self.lut_size = lut_size
        self._n_points = 4  # repo: [0,0], random, random, [1,1] -- cubic Bezier
        t = np.linspace(0.0, 1.0, lut_size)
        n = self._n_points - 1
        self._polynomial_array = np.array([
            comb(n, i) * (t ** (n - i)) * (1 - t) ** i
            for i in range(self._n_points)
        ]).astype(np.float32)

    def _sample_bezier_curve(self) -> tuple:
        # Repo: points = [[0,0], [rand,rand], [rand,rand], [1,1]]
        x_points = np.array(
            [0.0, np.random.uniform(0, 1), np.random.uniform(0, 1), 1.0],
            dtype=np.float32,
        )
        y_points = np.array(
            [0.0, np.random.uniform(0, 1), np.random.uniform(0, 1), 1.0],
            dtype=np.float32,
        )
        xvals = x_points @ self._polynomial_array
        yvals = y_points @ self._polynomial_array

        use_dissimilar = (
            self.mode == 'dissimilar'
            or (self.mode == 'random' and np.random.random() < 0.5)
        )
        if use_dissimilar:
            xvals = np.sort(xvals)  # yvals left as-is: can be non-monotonic
        else:
            xvals, yvals = np.sort(xvals), np.sort(yvals)
        return xvals, yvals

    def _apply_to_image(self, img: torch.Tensor, **params) -> torch.Tensor:
        # img: (C, D, H, W) -- curve sampled independently per channel
        dtype = img.dtype
        device = img.device
        img_np = img.detach().cpu().numpy().astype(np.float32)
        out = np.empty_like(img_np)

        for c in range(img_np.shape[0]):
            channel = img_np[c]
            low, high = float(channel.min()), float(channel.max())
            if high - low < 1e-6:
                out[c] = channel
                continue
            unit = (channel - low) / (high - low)  # normalize to [0, 1]
            xvals, yvals = self._sample_bezier_curve()
            mapped_unit = np.interp(unit.ravel(), xvals, yvals).reshape(channel.shape)
            out[c] = mapped_unit * (high - low) + low  # rescale back

        return torch.from_numpy(out).to(device=device, dtype=dtype)
