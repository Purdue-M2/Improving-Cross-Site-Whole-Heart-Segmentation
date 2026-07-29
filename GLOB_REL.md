# Path Refactor: Making This Repo Portable

Why every path in `slurm/` and `setup/` changed, in two stages, and the full
list of files touched. Written for whoever picks this repo up next and
wonders why a script looks different from whatever earlier copy they might
have seen.

## Stage 1 — the SLURM script bug

The original `slurm/*.slurm` scripts located their own repo root with:

```bash
REPO_ROOT="$(dirname "$0")/.."
```

This breaks under `sbatch`. SLURM copies the submitted script to a spool
directory (`/var/spool/slurmd/jobXXXX/...`) before running it, so at
execution time `$0` points at that spool copy, not the original file in
`whs_care/slurm/`. `dirname "$0"` therefore resolves to a directory that
doesn't contain the rest of the repo, and every downstream relative
reference (`../trainers`, `../setup/...`, `../inference/...`) silently
breaks or points at nothing.

**Fix**: use `$SLURM_SUBMIT_DIR` instead — SLURM sets this to the directory
you ran `sbatch` from, and it's valid on both login and compute nodes since
Vista's `$WORK`/`$SCRATCH`/`$HOME` are the same shared Lustre paths
everywhere. Every script now starts with:

```bash
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
```

and takes which environment to load as an explicit parameter instead of
guessing it from its own location:

```bash
: "${SETUP_FILE:?Set via --export=SETUP_FILE=setup/setup_ct_abg.txt (or setup_mri_cde.txt / setup_submission.txt)}"
source "$SETUP_FILE"
```

All companion-script references became plain relative paths
(`inference/calc_dice.py`, not `"$(dirname "$0")/../inference/calc_dice.py"`),
valid now that `cwd` is guaranteed to be the repo root.

This means: **you must always `sbatch` these scripts from `whs_care/`** —
that's the one convention the fix depends on. Each script's header now says
so explicitly.

## Stage 2 — making `setup/*.txt` need zero edits

The first pass only fixed `nnUNet_extTrainer` to be repo-relative
(`$PWD/trainers`); `nnUNet_raw`/`nnUNet_preprocessed`/`nnUNet_results` and
the checkpoint variables (`WEIGHTS`, `MR_WEIGHTS`) were left as absolute
placeholders (`/path/to/...`) for the recipient to fill in, on the
reasoning that imaging data and pretrained checkpoints genuinely live
outside the code repo.

That reasoning was overridden: instead, the repo now *owns* a `data/` and
`weights/` directory structure, and every env var in `setup/*.txt` points
into it via `$PWD`:

```bash
export nnUNet_raw="$PWD/data/ct_abg/raw"
export nnUNet_preprocessed="$PWD/data/ct_abg/preprocessed"
export nnUNet_results="$PWD/data/ct_abg/results"
export nnUNet_extTrainer="$PWD/trainers"
export WEIGHTS="$PWD/weights/ct_cardiac_checkpoint_final.pth"
```

`$PWD` is guaranteed to be the repo root here because every `slurm/*.slurm`
script `cd`s there before sourcing the setup file (Stage 1), and the
`data_split_creation.md` walkthrough always has you run split-creation
commands from the repo root too.

The result: nobody needs to edit `setup/*.txt` at all. The only actions
left for a new user are:
1. Populate `data/<split>/{raw,preprocessed,results}/` by following
   `data_split_creation.md` (which points `--dst`/`nnUNet_raw` etc. at
   these same `data/...` paths).
2. Drop the two pretrained checkpoints under `weights/`.
3. Fill in the cluster-specific `# CHANGE` lines in each `slurm/*.slurm`
   file (partition, allocation, conda activation) — these can't be made
   portable since every cluster names them differently.

## Files changed

**Modified — SLURM scripts (Stage 1: `$SLURM_SUBMIT_DIR` + `SETUP_FILE`)**
- `slurm/train.slurm`
- `slurm/preprocess.slurm`
- `slurm/predict_eval.slurm`
- `slurm/predict_blindval.slurm`
- `slurm/postprocess_lcc.slurm`

**Rewritten — env files (Stage 2: fully `$PWD`-relative)**
- `setup/setup_ct_abg.txt`
- `setup/setup_mri_cde.txt`
- `setup/setup_submission.txt`

**New directories (Stage 2 — repo now owns its data/weights layout)**
- `data/ct_abg/{raw,preprocessed,results}/`
- `data/mri_cde/{raw,preprocessed,results}/`
- `data/submission/{raw,preprocessed,results}/`
- `weights/`

(each populated with a `.gitkeep` placeholder so the empty dirs survive
`git add`)

**Updated docs**
- `data_split_creation.md` — every example command now uses `$PWD`-relative
  paths (`$PWD/data/ct_abg/raw/...`, etc.) instead of absolute placeholders,
  and calls out dropping checkpoints into `weights/`.
- `README.md` — "How to Run" section added, with the preamble explaining
  that `setup/*.txt` need no edits and only the SLURM `# CHANGE` lines do.
  The "2. Train" example commands originally referenced
  `PRETRAINED_WEIGHTS=$WEIGHTS`/`$MR_WEIGHTS` — that was a bug (`$WEIGHTS`
  only exists inside the setup file, sourced *inside* the SLURM script, not
  in the outer shell where `sbatch --export=...` is typed) and has been
  fixed to pass the literal relative path instead
  (`PRETRAINED_WEIGHTS=weights/ct_cardiac_checkpoint_final.pth`).

## Stage 3 — removing the repo-owned `weights/` directory

Stage 2 had this repo own a `weights/` directory and point `setup/*.txt`'s
`WEIGHTS`/`MR_WEIGHTS` at it via `$PWD`. That was reverted: `weights/` is
gone, `WEIGHTS`/`MR_WEIGHTS` no longer exist in `setup/*.txt`, and every
command that needs a pretrained checkpoint (`--source_plans` in step 1,
`PRETRAINED_WEIGHTS` in step 2) now takes an explicit external path
instead of a fixed in-repo one. Reasoning: this repo is meant to be
published (including as an anonymized copy for review), and shipping
~500MB of third-party pretrained checkpoints — or even just a fixed
expected filename tying back to their specific source dataset — doesn't
belong in that copy. Populating `data/{raw,preprocessed,results}` is still
this repo's job; supplying your own pretrained checkpoints is now
entirely the user's, same as `--raw_data_dir` already was.

## Net effect

Clone/copy this repo anywhere, on any cluster, populate `data/` per
`data_split_creation.md`, supply your own pretrained CT/MRI checkpoints
via `--source_plans`/`PRETRAINED_WEIGHTS`, fill in the `# CHANGE` lines in
`slurm/*.slurm`, and every command in the README's "How to Run" section
works verbatim — no path in `setup/` or `slurm/` needs to be touched.
