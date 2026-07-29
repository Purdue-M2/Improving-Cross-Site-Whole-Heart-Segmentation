# Post-Processing Methodology

Detailed writeup of the diagnostic workflow and every post-hoc,
no-retraining intervention tried against `nnUNetTrainerLayer2BezierDualNormCT`
on the CT AB/G split's Site-G holdout (20 cases). `README.md` has the
short version; this is the long version, including the two methods that
turned out to be no-ops — that's a real result too, and worth keeping so
nobody re-tries them from scratch.

All of the diagnostic drill-down below (per-case ranking, overlays,
connected-component analysis) is CT-only. LCC cleanup itself has since
also been evaluated on MRI (see `README.md`'s Results section) but hasn't
had the same failure-mode investigation MRI's weak structures (AO, PA)
would benefit from.

## Why post-processing first

Data augmentation had plateaued (0.9036 mean Dice for BiasField+Bezier,
several augmentation variants clustered within ~0.02 of each other — see
`README.md`'s "what else was tried"). Rather than guess at another loss
function or
augmentation, the approach here was: **diagnose concretely what's actually
wrong on the worst cases before proposing a fix**, then test each fix in
isolation so a regression on one structure can't hide inside a combined
result.

## Step 1 — Per-case, per-structure Dice ranking

`diagnostics/rank_percase_dice.py` computes Dice for every (case, label)
pair and writes a sortable CSV, printing the worst 5 cases overall and the
worst 5 per weak structure (RA, RV, PA).

```bash
python3 diagnostics/rank_percase_dice.py \
    --pred_dir /path/to/predictions \
    --gt_dir   /path/to/labelsTs \
    --out      percase_dice.csv
```

**Finding**: RV was the dominant weak structure — it was the single worst
label in 7 of the 8 worst-mean-Dice cases. One case (`Case7003`) had an
RV Dice of just 0.394, a clear outlier against every other RV score in the
0.65-0.80 range.

## Step 2 — Overlay visualization of the worst cases

`diagnostics/plot_worst_case_overlays.py` takes the ranked CSV and, for
each of the worst N cases, renders a 3-panel PNG (CT slice / GT mask /
predicted mask + GT contour) at the axial slice with the largest
ground-truth area for that case's worst structure.

```bash
python3 diagnostics/plot_worst_case_overlays.py \
    --csv percase_dice.csv \
    --img_dir /path/to/imagesTs --gt_dir /path/to/labelsTs --pred_dir /path/to/predictions \
    --out_dir worst_case_overlays --n 8
```

**Finding on Case7003 (RV, Dice 0.394)**: the single worst-case slice
(picked by largest GT area) actually looked *reasonable* — prediction
roughly matched GT there. The 3D Dice failure had to be elsewhere. Manually
plotting GT area vs. predicted area per z-slice showed the real story: GT
RV stays substantial (5,000-10,000 voxels) across nearly the entire
z-extent (z≈36 to z≈201), but the prediction **progressively shrinks**
after an early peak and drops to **zero** for a 15-slice stretch
(z=135-150) while GT still shows 5,000+ voxels there. Checking what the
model predicted *instead* in that dropout zone: mostly plain background
(4,260 of ~5,200 voxels), with some spillover into LA — not a confusion
with a neighboring structure, more like the model just stops segmenting
RV in that region. This is a **large contiguous regional miss**, not a
boundary/erosion issue and not a small interior hole.

**Finding on Case7001 (RA, Dice 0.7716)**: the overlay showed the main RA
blob looking reasonable, but with a small, clearly disconnected red
fragment in the top-left corner of the image — near the vertebral body,
nowhere close to the heart.

## Step 3 — Connected-component analysis

Following up on Case7001's stray fragment with `scipy.ndimage.label`:

```python
labeled, n = ndimage.label(pred_vol == 4)  # RA
sizes = ndimage.sum(pred_vol == 4, labeled, range(1, n+1))
# n=5 components; sizes = [964660, 382091, 70, 7, 6]
```

The second-largest component wasn't a tiny noise speck — **382,091
voxels, 28% of the total predicted RA volume**, spanning z=99 to z=277 (a
huge range), and ground truth at every one of those voxels says
"background." A pure false-positive connected region, unrelated to RA.

Dropping everything but the largest component: this one case's RA Dice
went from **0.7716 → 0.9183** (+0.147).

`diagnostics/analyze_fragmentation.py` generalizes this check across all
20 cases × 7 labels (140 pairs), categorizing each into:

```bash
python3 diagnostics/analyze_fragmentation.py \
    --pred_dir /path/to/predictions --gt_dir /path/to/labelsTs \
    --out fragmentation_report.csv
```

| Category | Count (of 140) | Definition |
|---|---|---|
| Clean, single component | 20 | No fragmentation at all |
| Trivial noise specks | 82 | Secondary components exist but are <2% of foreground |
| **Genuine fragmentation** | **38** | A real secondary chunk ≥2% of foreground |

**`Case7019` stands out**: it showed genuine fragmentation across *every
single structure* (LA: 39 components, AO: 13, LV: 17, RA: 37, PA: 25, RV:
67, Myo: 12) — not a per-structure issue, a whole-case issue, likely a
distinct image-quality or artifact problem specific to that scan. Worth a
closer look independent of any of the fixes below, though the
largest-component fix already recovers most of the damage for this case.

A few (case, label) pairs showed **negative** gain from largest-component
cleanup — `Case7003`/RV (-0.017), `Case7012`/RV (-0.008), `Case7004`/PA
(-0.021). Consistent with Case7003's diagnosis above: when the "second
component" is actually a real (if disconnected) piece of the structure
rather than a false positive, naively keeping only the largest component
throws away correct signal. This is why RV's aggregate gain from cleanup
(+0.012) is much smaller than RA's or LA's, despite RV having the worst
starting Dice.

## Method A — Largest-connected-component cleanup (kept, use this — current best)

`inference/postprocess_largest_component.py`. Per label, per case: label
connected components (`scipy.ndimage.label`), keep only the largest, relabel
everything else to background.

```bash
python3 inference/postprocess_largest_component.py \
    --pred_dir /path/to/predictions --out_dir /path/to/cleaned
```

Full per-structure result (before = BiasField+Bezier alone, after = with
LCC on top):

| Structure | Before | After | Δ |
|---|---|---|---|
| Myo | 0.9476 | 0.9477 | +0.0001 |
| LA | 0.9455 | **0.9606** | **+0.0151** |
| LV | 0.9419 | 0.9454 | +0.0035 |
| RA | 0.9017 | **0.9115** | **+0.0098** |
| RV | 0.7727 | 0.7813 | +0.0086 |
| AO | 0.9499 | **0.9647** | **+0.0148** |
| PA | 0.8656 | 0.8834 | +0.0178 |
| **Mean** | **0.9036** | **0.9135** | **+0.0099** |
| HD95 | 13.66 | **5.22** | **-8.44** |

Every structure improves; PA, LA, and AO improve the most in Dice, and
HD95 drops sharply (13.66 → 5.22) — LCC's main effect is cutting outlier
boundary distances from disconnected false-positive blobs, which HD95
punishes far more than mean Dice does.

## Method B — Hole-filling (tested, no effect — kept for reference)

`inference/postprocess_holefill.py`. Per label, `scipy.ndimage.binary_fill_holes`
on the binary mask, guarded to only convert voxels currently predicted
**background** (never overwrites a different real foreground class at a
true anatomical boundary).

```bash
python3 inference/postprocess_holefill.py \
    --pred_dir /path/to/predictions --out_dir /path/to/filled \
    --flag_csv holefill_changes.csv
```

**Result: exact no-op.** Across all 20 cases, the largest single change
was 97 voxels (`Case7019` — the whole-case fragmentation outlier),
everything else was 0-15 voxels. Zero cases crossed a 5% volume-change
threshold. Dice identical to baseline (0.9036) to 4 decimal places.

**Why**: this model's predictions essentially don't have small enclosed
interior holes to fill. Case7003's RV failure — the largest single-case
failure found — is a large contiguous region where the mask doesn't exist
at all, not a hole inside an otherwise-correct mask. Hole-filling has an
effective radius limited to genuinely enclosed cavities; it structurally
cannot address a regional dropout spanning dozens of slices.

## Method C — Anatomical adjacency bridging (tested, no effect — kept for reference)

`inference/postprocess_adjacency_bridge.py`. For known-adjacent structure
pairs (prototyped on RV-RA and RV-PA, both anchored on RV) that aren't
touching but are within a small gap (`--max_gap`, default 5 voxels): dilate
both structures until they meet, fill only that local overlap zone
(restricted to currently-background voxels), and assign the bridge to the
anchor label (RV). If the gap exceeds `max_gap`, skip — treated as a
genuine miss, not something to force.

```bash
python3 inference/postprocess_adjacency_bridge.py \
    --pred_dir /path/to/predictions --out_dir /path/to/bridged \
    --max_gap 5 --flag_csv bridge_changes.csv
```

**Result: exact no-op.** In 19 of 20 cases, RV already directly touches
both RA and PA with zero gap (`already_touching`, 0 voxels added). The one
exception (`Case7020`, RV-PA) had a gap exceeding `max_gap` and was
correctly left alone (`gap_too_large`) rather than forced. 0 of 40
pair-cases triggered an actual bridge. Dice identical to baseline.

**Why**: there's no "correctly-shaped-but-disconnected" failure mode in
this data for a local bridge to fix. The real RV/RA/PA problems are (a)
large regional misses (Case7003-style) and (b) fragmented false-positive
blobs (already handled by Method B) — neither is a small gap between two
otherwise-correct structures.

## Test matrix summary

| # | Config | Mean Dice | HD95 | Notes |
|---|---|---|---|---|
| 1 | Baseline (BiasField+Bezier only) | 0.9036 | 13.66 | |
| 2 | + LCC only | **0.9135** | **5.22** | Current best |
| 3 | + Hole-filling only | 0.9036 | 13.66 | No-op |
| 4 | + Adjacency-bridging only | 0.9036 | 13.66 | No-op |

## Leakage check (unrelated to the above, done alongside it)

Confirmed no case-ID overlap between the internal nnU-Net cross-validation
fold's train (32 cases) and val (8 cases) split for the CT AB/G dataset:

```python
import json
splits = json.load(open("splits_final.json"))
train, val = set(splits[0]["train"]), set(splits[0]["val"])
assert not (train & val)   # passes
```

This checks nnU-Net's own internal fold only — it's a separate question
from the Site-G holdout itself (Site G lives in a physically separate
`imagesTs`/`labelsTs` directory, never mixed into `imagesTr`).
