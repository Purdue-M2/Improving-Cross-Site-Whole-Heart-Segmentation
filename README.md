# CARE-WHS Cardiac Segmentation — BiasField + Bezier Method

Whole-heart segmentation (7 structures: Myo, LA, LV, RA, RV, AO, PA) from
cardiac CT and MRI, built on nnU-Net v2 with a TotalSegmentator-pretrained
init. This repo covers one specific method line — intensity augmentation
(BiasField + a monotonic Bezier curve) plus two cheap inference-time
fixes — pulled out of a larger, messier exploration repo for handoff.

**Current best (CT, Site-G OOD holdout, 20 cases): 0.9156 mean DSC**, up
from 0.9006 for the augmentation alone. See Results below for the full
per-structure table and how each piece contributes.

## TotalSegmentator Pretrained Weights (CT and MRI)
https://drive.google.com/drive/folders/1aHZK-MdT0LvUTScgZ38JtDsXdpMzGnUi?usp=sharing 

## Repo layout

```
whs_care/
├── README.md                    (this file)
├── data_split_creation.md       how to build all 4 datasets from raw data
├── trainers/                    the actual nnU-Net trainer + transforms
│   ├── bias_field_transform.py
│   ├── bezier_dualnorm_transform.py
│   └── nnUNetTrainerLayer2BezierDualNorm.py   <- the trainer classes
├── inference/                   post-hoc, no-retrain inference scripts
│   ├── infer_rv_boost.py
│   ├── postprocess_largest_component.py
│   └── calc_dice.py
├── splits/                      split-creation scripts + reference JSONs
│   ├── prepare_raw.py
│   ├── setup_ab_g_split.py
│   ├── setup_cd_e_split.py
│   └── *.json                   (actual dataset.json / splits_final.json used)
├── slurm/                       parameterized SLURM job templates
└── setup/                       env files (nnUNet_raw/preprocessed/results, etc.)
```

Every script has its own header docstring/comment explaining what it does
and how to invoke it — this README stays at the "why" / "what did we find"
level.

## Method

**Trainer**: `nnUNetTrainerLayer2BezierDualNormCT` / `...MRI` in
`trainers/nnUNetTrainerLayer2BezierDualNorm.py`. Adds two intensity
augmentations on top of nnU-Net's own default pipeline, no mirroring
(cardiac anatomy is left/right asymmetric, so flips are wrong, not just
unhelpful):

1. **BiasFieldTransform3D** (p=0.30) — a smooth multiplicative field
   (3x3x3 random control points, trilinearly upsampled), simulating
   scanner-induced low-frequency intensity variation.
2. **DualNormBezierIntensityTransform3D** (p=0.25, `mode='similar'`) — a
   random monotonic Bezier curve remapping the intensity histogram.
   Monotonic by construction, so structure ordering (e.g. blood pool
   brighter than myocardium) is always preserved — unlike less constrained
   intensity transforms (see "What didn't work" below).

**Why these two specifically**: an ablation on CT (BiasField alone: 0.904,
BiasField+Fourier: 0.861, Bezier alone: 0.9045) found Fourier-domain
augmentation actively hurts fine-boundary structures on CT (LA, RV) —
CT intensities are physically standardized (HU), so swapping Fourier
amplitude spectra between cases produces implausible images rather than
realistic scanner variation. Bezier's monotonic constraint avoids this
failure mode while still perturbing contrast, and pairs with BiasField
without the Fourier downside.

**Two inference-time fixes**, found via a diagnostic pass (per-case Dice
ranking → overlay visualization of worst cases → connected-component
analysis), stack for a further gain with zero retraining:

1. **RV logit boost** (`inference/infer_rv_boost.py`) — multiply the RV
   channel's logits by 1.3x before argmax. RV was the single weakest
   structure everywhere in this project; boosting it at inference nudges
   close calls in its favor.
2. **Largest-connected-component cleanup**
   (`inference/postprocess_largest_component.py`) — keep only the largest
   connected component per label, drop everything else. Found by
   inspecting a specific failure: one case's predicted right atrium had a
   second, spatially disjoint blob covering ~28% of its total predicted
   volume, sitting over what ground truth said was plain background —
   pure false positive, not a legitimate secondary region. Across all 20
   Site-G cases, 38 of 140 (case, label) predictions had genuine
   fragmentation like this (as opposed to trivial noise specks or clean
   single components).

## Results (CT, Site-G OOD holdout, 20 cases)

| Structure | Baseline (aug only) | + RV-boost 1.3x | + LCC cleanup | **+ both** |
|---|---|---|---|---|
| Myo | 0.947 | 0.947 | 0.948 | 0.948 |
| LA | 0.939 | 0.946 | 0.961 | 0.959 |
| LV | 0.938 | 0.942 | 0.945 | 0.945 |
| RA | 0.893 | 0.904 | 0.912 | 0.913 |
| RV | 0.769 | 0.797 | 0.781 | **0.816** |
| AO | 0.944 | 0.950 | 0.965 | 0.964 |
| PA | 0.874 | 0.859 | 0.883 | 0.864 |
| **Mean** | **0.9006** | **0.9064** | **0.9135** | **0.9156** |

RV benefits most from combining both (0.769 → 0.816) — the two fixes
attack different failure modes (boost shifts close-call voxels; cleanup
removes disconnected false positives) and compound rather than cancel. PA
gives up a little (0.883 → 0.864) when both are combined — worth
investigating in isolation if you're chasing PA specifically.

**MRI status: not yet run.** Everything above is CT-only. The MRI
equivalent (`nnUNetTrainerLayer2BezierDualNormMRI`) has only been trained
on the full submission dataset (no holdout) — it has **never been trained
or evaluated on the MRI CD/E OOD split** (`Dataset014_MR_RealCD` in
`data_split_creation.md`). A solo Bezier-only (no BiasField) MRI run
exists on that split but isn't the same method. This is probably the
highest-value next step if you want an MRI number that means anything.

## What else was tried (and didn't make the cut)

Kept brief on purpose — ask if you want the details on any of these.

- **GIN** (random-CNN intensity remapping) — worse than BiasField+Bezier
  in every configuration (solo: 0.757, +BiasField: 0.763). Unconstrained
  remapping produces anatomically implausible intensity orderings
  (myocardium brighter than blood pool), which is exactly the failure mode
  the monotonic Bezier curve was chosen to avoid.
- **SLAug Bezier variant** — a different Bezier curve construction from a
  different source repo, scored 0.819 vs DualNorm's 0.9045 solo. Similar
  idea, worse in practice on this data.
- **Contrastive/BoDa loss** (cross-site feature alignment, from an
  nnU-Net "Layer3" domain-generalization trainer) — didn't beat plain
  augmentation; contrastive loss specifically seemed to overfit with only
  2-3 sites available.
- **Topology-aware loss** (penalize anatomically-implausible neighboring
  label combinations) — actively hurt (0.868 vs 0.901 baseline), including
  on the exact structures it targeted (RA, PA). Root cause: the
  "adjacency" check used a fixed 1-voxel neighborhood radius, which
  systematically penalizes the *interior* of any structure thicker than 1
  voxel from its neighbor — i.e. it penalizes correctly-segmented thick
  structures, not just genuine disconnections. Fixable in principle (much
  larger radius, or a proper connected-component/dilate-until-touch check)
  but not attempted further given time constraints.
- **MedSAM2** (zero-shot ensemble, then finetuned 15 and 150 epochs on the
  CT AB/G split) — every variant landed 0.15-0.35 Dice behind nnU-Net on
  every structure. Zero-shot ensembling with nnU-Net actively hurt
  (0.881 vs 0.964 nnU-Net-alone on a different, non-held-out split).
  Finetuning narrowed the gap only slightly even after 10x more epochs,
  and longer training sometimes made specific structures worse (LV, AO)
  despite lower training loss — likely overfitting on very little data
  (40 training cases). Bbox-prompted video segmentation just doesn't seem
  well-matched to this task at this data scale.
- **Hole-filling and adjacency-bridging post-processing** — both
  implemented and tested in isolation, both came back as exact no-ops on
  this data (0.9006, identical to baseline to 4 decimal places). RV's
  failures are large contiguous regional misses, not small enclosed
  holes; and RV already directly touches RA/PA in 19/20 cases with zero
  gap, so there was nothing to bridge. Not wasted effort — this is a
  genuine negative result that rules out two plausible-sounding fixes.

## Suggestions if you're picking this up

- **Run the MRI CD/E eval** (see above) — this is the biggest gap. Train
  `nnUNetTrainerLayer2BezierDualNormMRI` on `Dataset014_MR_RealCD`, then
  run the same per-case-Dice → overlay → connected-component diagnostic
  loop used for CT (nothing MRI-specific should be needed, but MRI may
  have different dominant failure modes — worth checking rather than
  assuming CT's story carries over).
- **Investigate PA's regression** when RV-boost and LCC are combined
  (0.883 → 0.864) — likely LCC is dropping a legitimate secondary PA
  branch/lobe that the boost makes more prominent. Worth checking with an
  overlay on whichever case regresses most.
- **RV boost value wasn't fully swept past 1.5** — the sweep (1.0, 1.1,
  1.2, 1.3, 1.5) was monotonically increasing for RV itself; higher values
  weren't tried because PA started dropping. If PA's regression gets
  fixed independently, revisit whether a higher RV boost is then worth it.
- **The topology loss idea isn't dead**, just the 1-voxel-radius
  implementation is. A version using a genuine connected-component/
  dilate-until-touch check (rather than a fixed small convolution kernel)
  might behave very differently — this was flagged but not attempted.
- **Ensemble across the top few CT configs** (BiasField-only,
  BiasField+Bezier, RV-boosted+LCC) was suggested but not executed this
  round — given how close the top results are (0.904-0.9156) and that
  different configs have different per-structure strengths, this is
  plausibly worth a few more points.
