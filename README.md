# CARE-WHS Cardiac Segmentation — BiasField + Bezier Method

Whole-heart segmentation (7 structures: Myo, LA, LV, RA, RV, AO, PA) from
cardiac CT and MRI, built on nnU-Net v2 with a TotalSegmentator-pretrained
init. This repo covers one specific method line — intensity augmentation
(BiasField + a monotonic Bezier curve) plus a cheap inference-time fix —
pulled out of a larger, messier exploration repo for handoff.

**Current best: CT (Site-G OOD holdout, n=20) 0.9135 mean Dice / 5.22 HD95,
MRI (Site-E OOD holdout, n=26) 0.7830 mean Dice / 19.30 HD95** — both with
BiasField + Bezier augmentation + LCC cleanup. See Results below for the
full per-structure tables and how each piece contributes.

## Repo layout

```
whs_care/
├── README.md                    (this file)
├── data_split_creation.md       how to build all 4 datasets from raw data
├── trainers/                    the actual nnU-Net trainer + transforms --
│   │                            copied verbatim from the parent exploration
│   │                            repo (only import style adapted for
│   │                            standalone flat-file use), not reconstructed
│   ├── bias_field_transform.py
│   ├── bezier_dualnorm_transform.py
│   └── nnUNetTrainerLayer2BezierDualNorm.py   <- the trainer classes
├── inference/                   post-hoc, no-retrain inference scripts
│   ├── postprocess_largest_component.py
│   └── calc_dice.py
├── splits/                      split-creation scripts + reference JSONs
│   ├── prepare_raw.py
│   ├── setup_ab_g_split.py
│   ├── setup_cd_e_split.py
│   └── *.json                   (actual dataset.json / splits_final.json used)
├── slurm/                       parameterized SLURM job templates (sbatch ...)
├── scripts/                     same jobs as plain .sh -- run directly inside
│   │                            an interactive/srun session (or, for the
│   │                            CPU-only LCC step, on a login node)
│   └── 01_transfer_plans.py     plans-transfer utility (no SLURM needed either way)
└── setup/                       env files (nnUNet_raw/preprocessed/results, etc.)
```

Every script has its own header docstring/comment explaining what it does
and how to invoke it — this README stays at the "why" / "what did we find"
level.

## How to Run

This repo is fully self-contained and path-agnostic: clone/copy it
anywhere, and no file under `setup/`, `slurm/`, or `scripts/` needs a path
edited. Three rules make that true — follow them and every command below
works verbatim.

1. **Run every job from the repo root** (`whs_care/`) — either
   `sbatch slurm/<name>.slurm ...` (goes through the scheduler, needed to
   actually get a GPU node allocation) or `bash scripts/<name>.sh ...` (runs
   immediately in your current shell — use this inside an interactive/srun
   session you already have a GPU on, or for `postprocess_lcc.sh`, which is
   CPU-only and fast enough to run right on a login node). Every `slurm/*`
   file has a matching `scripts/*.sh` — same env vars, same logic, just
   `VAR=val bash scripts/name.sh` instead of `sbatch --export=VAR=val
   slurm/name.slurm`.
2. **`setup/*.txt` need zero edits.** They already point `nnUNet_raw` /
   `nnUNet_preprocessed` / `nnUNet_results` at `data/<split>/...` and
   `nnUNet_extTrainer` at `trainers/` — all resolved from `$PWD`, which
   every `slurm/*.slurm` and `scripts/*.sh` file `cd`s to (the repo root)
   before sourcing anything. Pretrained checkpoints are the one thing
   `setup/*.txt` deliberately doesn't manage — see below.
3. **Fill in two things before running anything:**
   - Populate `data/<split>/{raw,preprocessed,results}/` by following
     `data_split_creation.md`.
   - Get your own pretrained CT and MRI checkpoints (e.g. TotalSegmentator
     cardiac CT / MRI organs models) and pass their paths directly via
     `--source_plans` (step 1) and `PRETRAINED_WEIGHTS` (step 2) below —
     this repo doesn't ship or expect a fixed location for them.
   - Fill in the cluster-specific `# CHANGE` lines in every `slurm/*.slurm`
     and `scripts/*.sh` file (conda activation path; `slurm/*.slurm` also
     has partition/allocation) — these genuinely can't be made portable
     since every cluster names them differently.

Everything below shows the `sbatch`/`slurm/` form; swap in `bash
scripts/<name>.sh` with the same `VAR=val` pairs (no `--export=`) to run
the same job directly instead.

### 1. Preprocess (once per dataset)

Transfer the pretrained TotalSegmentator plans onto the dataset, then
preprocess:

```bash
export nnUNet_preprocessed="$PWD/data/ct_abg/preprocessed"
python3 scripts/01_transfer_plans.py \
    --source_plans /path/to/your/ct_cardiac_checkpoint/plans.json \
    --target_dataset Dataset009_split1_AB_base \
    --target_plans_name totseg_nnUNetPlans

sbatch --export=DATASET_ID=009,SETUP_FILE=setup/setup_ct_abg.txt \
    slurm/preprocess.slurm
```
Repeat for each dataset you plan to use — `--source_plans` is the
`plans.json` bundled with whichever pretrained checkpoint you're
initializing from (a TotalSegmentator cardiac CT checkpoint for CT splits,
a TotalSegmentator MRI organs checkpoint for MRI splits):

| DATASET_ID | Split | SETUP_FILE |
|---|---|---|
| 009 | CT AB/G | `setup/setup_ct_abg.txt` |
| 014 | MRI CD/E | `setup/setup_mri_cde.txt` |
| 001 | CT full submission | `setup/setup_submission.txt` |
| 002 | MRI full submission | `setup/setup_submission.txt` |

### 2. Train

Same `sbatch` shape for all four — swap `DATASET_ID` / `TRAINER` /
`SETUP_FILE` per the dataset table above (CT always uses
`nnUNetTrainerLayer2BezierDualNormCT`, MRI always uses `...MRI`), and point
`PRETRAINED_WEIGHTS` at your own checkpoint (same one whose `plans.json`
you used in step 1):

```bash
sbatch --export=DATASET_ID=009,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
SETUP_FILE=setup/setup_ct_abg.txt,PRETRAINED_WEIGHTS=/path/to/your/ct_cardiac_checkpoint.pth \
    slurm/train.slurm
```

Re-running the exact same command after a job dies/times out auto-resumes
from `checkpoint_latest.pth` — no `--c` needed, `train.slurm` detects it.

### 3. Evaluate against ground truth (CT AB/G, MRI CD/E only — these are
the two splits with a held-out labeled test set)

```bash
sbatch --export=DATASET_ID=009,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
SETUP_FILE=setup/setup_ct_abg.txt,\
IMAGES_TS=data/ct_abg/raw/Dataset009_split1_AB_base/imagesTs,\
LABELS_TS=data/ct_abg/raw/Dataset009_split1_AB_base/labelsTs,\
OUTDIR=data/ct_abg/results/predictions_ct_abg \
    slurm/predict_eval.slurm
```
Same pattern for MRI CD/E: `DATASET_ID=014`, `TRAINER=...MRI`,
`SETUP_FILE=setup/setup_mri_cde.txt`, paths under `data/mri_cde/...`.
Prints a per-class Dice table at the end.

### 4. Apply the post-hoc cleanup fix

```bash
sbatch --export=PRED_DIR=data/ct_abg/results/predictions_ct_abg,\
OUT_DIR=data/ct_abg/results/predictions_ct_abg_lcc,\
LABELS_TS=data/ct_abg/raw/Dataset009_split1_AB_base/labelsTs \
    slurm/postprocess_lcc.slurm
```
This reproduces the 0.9135 best result (see Results below).

### 5. Predict on the competition blind validation set

```bash
sbatch --export=DATASET_ID=001,TRAINER=nnUNetTrainerLayer2BezierDualNormCT,\
SETUP_FILE=setup/setup_submission.txt,\
IMAGES_TS=data/submission/raw/Dataset001_CARE_CT/imagesTs,\
OUTDIR=data/submission/results/submission_ct \
    slurm/predict_blindval.slurm
```
Same pattern for MRI with `DATASET_ID=002`, `TRAINER=...MRI`, and
Dataset002's `imagesTs`. No ground truth here, so no Dice table — just
verify the label remap before actually submitting (internal 1-7 → MM-WHS
205/420/500/550/600/820/850, see the Method section below).

## Method

**Trainer**: `nnUNetTrainerLayer2BezierDualNormCT` / `...MRI` in
`trainers/nnUNetTrainerLayer2BezierDualNorm.py`. This file, plus
`bias_field_transform.py` and `bezier_dualnorm_transform.py` alongside it,
are copied verbatim from the parent exploration repo's
`nnunet_extensions/` (only the two import lines in the trainer file are
adapted, from package imports to flat imports, since these three files
ship standalone here rather than inside that package) — not reimplemented
from scratch, so the augmentation logic is guaranteed identical to what
actually produced the results below. Adds two intensity augmentations on
top of nnU-Net's own default pipeline, no mirroring (cardiac anatomy is
left/right asymmetric, so flips are wrong, not just unhelpful):

1. **BiasFieldTransform3D** (p=0.30) — a smooth multiplicative field
   (3x3x3 random control points, trilinearly upsampled), simulating
   scanner-induced low-frequency intensity variation.
2. **DualNormBezierIntensityTransform3D** (p=0.25, `mode='similar'`) — a
   random monotonic Bezier curve remapping the intensity histogram.
   Monotonic by construction, so structure ordering (e.g. blood pool
   brighter than myocardium) is always preserved — unlike less constrained
   intensity transforms (see "What didn't work" below).

**Why these two specifically**: an ablation on CT (Site-G OOD holdout,
n=20) shows each piece adding on its own, and the two together adding
more than either alone:

| Variant | Mean Dice | HD95 |
|---|---|---|
| Base (no augmentation) | 0.8350 | 33.25 |
| BiasField alone | 0.8949 | 13.01 |
| Bezier alone | 0.8876 | 20.15 |
| BiasField + Bezier | 0.9036 | 13.66 |

Separately, Fourier-domain augmentation was tried in place of Bezier and
found to actively hurt fine-boundary structures on CT (LA, RV) — CT
intensities are physically standardized (HU), so swapping Fourier
amplitude spectra between cases produces implausible images rather than
realistic scanner variation. Bezier's monotonic constraint avoids this
failure mode while still perturbing contrast, and pairs with BiasField
without the Fourier downside.

**One inference-time fix**, found via a diagnostic pass (per-case Dice
ranking → overlay visualization of worst cases → connected-component
analysis), gives a further gain with zero retraining:

**Largest-connected-component cleanup**
(`inference/postprocess_largest_component.py`) — keep only the largest
connected component per label, drop everything else. Found by inspecting a
specific failure: one case's predicted right atrium had a second,
spatially disjoint blob covering ~28% of its total predicted volume,
sitting over what ground truth said was plain background — pure false
positive, not a legitimate secondary region. Across all 20 Site-G cases,
38 of 140 (case, label) predictions had genuine fragmentation like this
(as opposed to trivial noise specks or clean single components).

## Results

### CT (train: A+B, test: G, n=20)

| Variant | Myo | LA | LV | RA | RV | AO | PA | Dice | HD95 |
|---|---|---|---|---|---|---|---|---|---|
| Base | 0.9183 | 0.9269 | 0.8747 | 0.8708 | 0.5244 | 0.9312 | 0.7991 | 0.8350 | 33.25 |
| Base + LCC | 0.9229 | 0.9498 | 0.9390 | 0.8868 | 0.5409 | 0.9662 | 0.8044 | 0.8586 | 9.12 |
| Bias | 0.9485 | 0.9233 | 0.9404 | 0.9099 | 0.7793 | 0.9270 | 0.8363 | 0.8949 | 13.01 |
| Bezier | 0.9399 | 0.9103 | 0.9292 | 0.9084 | 0.7460 | 0.9302 | 0.8489 | 0.8876 | 20.15 |
| Bias + Bezier | 0.9476 | 0.9455 | 0.9419 | 0.9017 | 0.7727 | 0.9499 | 0.8656 | 0.9036 | 13.66 |
| **Bias + Bezier + LCC** | **0.9477** | **0.9606** | **0.9454** | **0.9115** | **0.7813** | **0.9647** | **0.8834** | **0.9135** | **5.22** |

### MRI (train: C+D, test: E, n=26)

| Variant | Myo | LA | LV | RA | RV | AO | PA | Dice | HD95 |
|---|---|---|---|---|---|---|---|---|---|
| Base | 0.7830 | 0.8881 | 0.9302 | 0.8909 | 0.8207 | 0.5252 | 0.5481 | 0.7695 | 24.50 |
| Base + LCC | 0.7910 | 0.8885 | 0.9314 | 0.8933 | 0.8366 | 0.5106 | 0.5492 | 0.7715 | 20.13 |
| Bezier | 0.8025 | 0.8919 | 0.9332 | 0.8936 | 0.8510 | 0.5297 | 0.5455 | 0.7782 | 23.23 |
| Bias | 0.7990 | 0.8887 | 0.9328 | 0.8828 | 0.8439 | 0.5294 | 0.5419 | 0.7740 | 21.83 |
| Bias + Bezier | 0.8081 | 0.8898 | 0.9347 | 0.8929 | 0.8582 | 0.5356 | 0.5457 | 0.7807 | 20.87 |
| **Bias + Bezier + LCC** | **0.8082** | **0.8898** | **0.9347** | **0.8974** | **0.8606** | **0.5443** | **0.5460** | **0.7830** | **19.30** |

LCC helps in every configuration on both modalities, and stacking it on
top of the full augmentation combo (Bias+Bezier) gives both the best mean
Dice and, more dramatically, the best HD95 (CT: 13.66 → 5.22; MRI:
20.87 → 19.30) — LCC's main effect is trimming large outlier boundary
errors from disconnected false-positive blobs, which HD95 is far more
sensitive to than mean Dice. See `POST_PROC.md` for the full diagnostic
writeup behind the LCC fix, including two other post-hoc fixes that were
tried and turned out to be no-ops.

MRI's absolute numbers are well behind CT's (0.7830 vs 0.9135 mean Dice) —
AO and PA are the weak structures on MRI (both ~0.54), the mirror image of
CT where RV is the weak one (~0.78). Worth a dedicated diagnostic pass
(per-case Dice ranking → overlay → connected-component analysis, same
process used for CT in `POST_PROC.md`) rather than assuming CT's failure
modes carry over.

## What else was tried (and didn't make the cut)

Kept brief on purpose — ask if you want the details on any of these.

- **GIN** (random-CNN intensity remapping) — worse than BiasField+Bezier
  in every configuration (solo: 0.757, +BiasField: 0.763). Unconstrained
  remapping produces anatomically implausible intensity orderings
  (myocardium brighter than blood pool), which is exactly the failure mode
  the monotonic Bezier curve was chosen to avoid.
- **SLAug Bezier variant** — a different Bezier curve construction from a
  different source repo, scored 0.819 vs DualNorm's 0.8876 solo. Similar
  idea, worse in practice on this data.
- **Contrastive/BoDa loss** (cross-site feature alignment, from an
  nnU-Net "Layer3" domain-generalization trainer) — didn't beat plain
  augmentation; contrastive loss specifically seemed to overfit with only
  2-3 sites available.
- **Topology-aware loss** (penalize anatomically-implausible neighboring
  label combinations) — actively hurt (0.868 vs 0.9036 baseline), including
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
  this data (0.9036, identical to baseline to 4 decimal places). RV's
  failures are large contiguous regional misses, not small enclosed
  holes; and RV already directly touches RA/PA in 19/20 cases with zero
  gap, so there was nothing to bridge. Not wasted effort — this is a
  genuine negative result that rules out two plausible-sounding fixes.

## Suggestions if you're picking this up

- **Run the MRI diagnostic pass** (per-case Dice ranking → overlay →
  connected-component analysis, same process used for CT in
  `POST_PROC.md`) — MRI is now trained and evaluated on the CD/E split,
  but nobody has looked at *why* AO and PA are so much weaker there
  (~0.54 each) the way the CT diagnostic pass explained RV.
- **The topology loss idea isn't dead**, just the 1-voxel-radius
  implementation is. A version using a genuine connected-component/
  dilate-until-touch check (rather than a fixed small convolution kernel)
  might behave very differently — this was flagged but not attempted.
- **Ensemble across the top few CT configs** (BiasField-only,
  BiasField+Bezier, BiasField+Bezier+LCC) was suggested but not executed
  this round — given how close the top results are (0.8949-0.9135) and
  that different configs have different per-structure strengths, this is
  plausibly worth a few more points.
