# Data Split Creation

How to go from the raw CARE-WHS 2025 challenge download to every dataset
referenced in this repo. Four datasets total:

| Dataset | Modality | Train | Test | Purpose |
|---|---|---|---|---|
| CT AB/G split | CT | 40 (Sites A+B) | 20 (Site G) | Main dev/eval loop -- Site G is a genuine OOD holdout |
| MRI CD/E split | MRI | 20 (Sites C+D) | 26 (Site E) | Same idea for MRI |
| CT full submission | CT | 60 (A+B+G) | -- (blind val only) | The model actually submitted to the competition |
| MRI full submission | MRI | 46 (C+D+E) | -- (blind val only) | Same for MRI |

The two "split" datasets exist because the actual competition blind
validation set has **no locally-available ground truth** -- you can't
compute Dice against it yourselves. Holding out an entire site (never seen
in training) from the labeled training data gives a real out-of-distribution
signal you can score locally, which is what every result in `README.md` is
measured against. The two "full submission" datasets use every labeled case
with no holdout, since that's what should ship for the actual competition
entry -- more training data should only help there.

## Step 0 — Raw download layout

This assumes the CARE-WHS 2025 challenge's own directory layout:
```
<raw_data_dir>/
  train/
    A ct_train/{case}_image.nii.gz, {case}_label.nii.gz     (Site A, CT)
    B ct_train/...                                            (Site B, CT)
    G ct_train/...                                            (Site G, CT)
    C and D mr_train/...                                      (Sites C+D, MRI)
    E mr_train/...                                            (Site E, MRI)
  val/
    ct_val/{case}_image.nii.gz          (blind, no labels -- competition val)
    mr_val/{case}_image.nii.gz          (blind, no labels -- competition val)
```
Ground-truth label volumes use MM-WHS intensity values (205, 420, 500, 550,
600, 820, 850 for Myo/LA/LV/RA/RV/AO/PA respectively) -- everything in this
repo remaps those to internal class indices 1-7 immediately on ingest, so
every trainer/script downstream only ever sees indices 0-7.

If a future challenge year changes this layout, adjust `FOLDER_MAP` /
`VAL_FOLDER_MAP` at the top of `splits/prepare_raw.py` accordingly.

## Step 1 — Build the full nnU-Net raw datasets (no holdout)

Everything below assumes you're running from the repo root (`whs_care/`) --
`data/` is a relative directory inside this repo (see `setup/*.txt`), not
somewhere else on your filesystem. There's no path editing to do; just
populate it.

```bash
export nnUNet_raw="$PWD/data/submission/raw"
python3 splits/prepare_raw.py --raw_data_dir /path/to/care_whs_download --dst "$nnUNet_raw"
```
(`--raw_data_dir` is the one genuinely external path here -- wherever you
downloaded the CARE-WHS challenge data to. Everything this repo produces
from that point on stays inside `data/`.)

This produces `Dataset001_CARE_CT` (60 cases) and `Dataset002_CARE_MR` (46
cases) directly under `$nnUNet_raw`, each with `imagesTr`/`labelsTr`
populated from the labeled training folders, and `imagesTs` populated with
the **unlabeled** blind validation cases (no labels -- these are what you
predict on for actual competition submission, see `predict_blindval.slurm`).

Also get your own two pretrained TotalSegmentator checkpoints (cardiac CT,
MRI organs) ready now -- this repo doesn't ship them or expect them at a
fixed path; you'll pass their locations directly via `--source_plans`
(Step 3 below) and `PRETRAINED_WEIGHTS` (see README.md's "How to Run").

## Step 2 — Derive the AB/G and CD/E OOD splits

Both split-creation scripts read from the full datasets built in Step 1 and
never touch the raw download again.

**CT AB/G split:**
```bash
python3 splits/setup_ab_g_split.py \
    --src "$nnUNet_raw/Dataset001_CARE_CT" \
    --dst "$PWD/data/ct_abg/raw/Dataset009_split1_AB_base"
```
Site is inferred from the case ID's digit (`Case1xxx` -> A, `Case2xxx` -> B,
`Case7xxx` -> G) -- this is the CARE-WHS challenge's own numbering
convention, not something this script invents. Reference output already in
this repo: `splits/ct_abg_dataset.json`.

**MRI CD/E split:**
```bash
python3 splits/setup_cd_e_split.py \
    --src "$nnUNet_raw/Dataset002_CARE_MR" \
    --dst "$PWD/data/mri_cde/raw/Dataset014_MR_RealCD"
```
`Case3xxx` -> Sites C/D (train), `Case5xxx` -> Site E (test). Symlinks by
default (cheap -- MRI volumes aren't duplicated on disk); pass `--copy` if
you need real files (e.g. to move the split to another filesystem later --
symlinks pointing at `data/submission/raw/...` would break if that gets
moved independently).
Reference output: `splits/mri_cde_dataset.json`.

**numbering note:** the dataset IDs (009, 014, 001, 002) are arbitrary --
nnU-Net just needs a unique 3-digit ID per dataset folder name
(`DatasetXXX_<name>`). Reuse these exact IDs only if it's convenient; change
them freely as long as the corresponding `-d` flag in every `nnUNetv2_*`
command and every `--export=DATASET_ID=...` in the SLURM scripts matches
whatever you actually used.

## Step 3 — Transfer plans + preprocess (once per dataset)

Every dataset needs nnU-Net's plans transferred from a pretrained
TotalSegmentator checkpoint before preprocessing, so training uses the same
patch size / spacing / architecture as the checkpoint you're initializing
from:

```bash
export nnUNet_preprocessed="$PWD/data/ct_abg/preprocessed"
python3 scripts/01_transfer_plans.py \
    --source_plans /path/to/your/ct_cardiac_checkpoint/plans.json \
    --target_dataset Dataset009_split1_AB_base \
    --target_plans_name totseg_nnUNetPlans
```
(for an MRI split, point `--source_plans` at your MRI organs checkpoint's
`plans.json` instead. `--source_plans` is the one genuinely external path
here -- the plans.json bundled with whichever pretrained checkpoint you're
transferring from.)

Then preprocess (run from the repo root; the SLURM script `cd`s there
itself, but you're launching `sbatch` from there too):
```bash
sbatch --export=DATASET_ID=009,SETUP_FILE=setup/setup_ct_abg.txt,PLANS=totseg_nnUNetPlans \
    slurm/preprocess.slurm
```

Repeat both steps for each of the four datasets (009 CT AB/G, 014 MRI CD/E,
001 CT submission, 002 MRI submission) -- each needs its own plans
transfer + preprocessing pass since each is a distinct nnU-Net dataset
folder, even where two share the same underlying cases (e.g. Dataset009 is
a subset of Dataset001).

## Step 4 — Verify no leakage

Before training, spot-check that the internal nnU-Net cross-validation fold
(used only for training-time validation loss, *not* the OOD holdout) has no
case-ID overlap between its own train/val split:

```python
import json
splits = json.load(open("data/ct_abg/preprocessed/Dataset009.../splits_final.json"))
train, val = set(splits[0]["train"]), set(splits[0]["val"])
assert not (train & val), "leakage in internal fold split!"
```

This checks nnU-Net's own auto-generated internal fold, not the AB/G or
CD/E holdout itself (Site G / Site E are separate directories entirely --
`imagesTs`/`labelsTs` -- so there's no risk of them leaking into `imagesTr`
unless you copy files there yourself).

## Reference files in this repo

- `splits/ct_abg_dataset.json`, `splits/ct_abg_splits_final.json` -- actual
  dataset.json and the internal 32-train/8-val fold-0 split used for the
  CT AB/G results in `README.md`. Diff against your own regenerated version
  if something doesn't match.
- `splits/mri_cde_dataset.json` -- same, for MRI CD/E.
