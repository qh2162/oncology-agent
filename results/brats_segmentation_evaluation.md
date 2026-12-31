# BraTS/MSD whole-tumor segmentation evaluation

Classical, fully automatic FLAIR whole-tumor segmentation
(`oncology_agent/mri_segmentation.py`), evaluated on the Medical
Segmentation Decathlon Task01_BrainTumour. Per-case metrics:
[`brats_segmentation_evaluation.json`](brats_segmentation_evaluation.json).
Figure: [`../figures/brats_dice.png`](../figures/brats_dice.png)
(regenerate with `scripts/make_brats_figure.py`).

## Data and sample

- Source: Medical Segmentation Decathlon Task01_BrainTumour, a
  BraTS 2016/2017 subset (dataset.json reference: BraTS 2017),
  licence CC-BY-SA 4.0, public download, no registration. The
  archive's `dataset.json` declares modality channel 0 = FLAIR
  (1 = T1w, 2 = t1gd, 3 = T2w) and labels 0 = background,
  1 = edema, 2 = non-enhancing tumor, 3 = enhancing tumour;
  whole tumor here is label > 0.
- 484 labelled training cases in the archive. 40 cases were drawn
  with `random.Random(42).sample` from the sorted case list after
  excluding BRATS_275–BRATS_294 (duplicates of BRATS_001–BRATS_020
  at a different intensity scale), leaving a pool of 464. The first
  10 drawn cases are the development split; the remaining 30 are
  the evaluation split. The two splits are disjoint, one volume
  per case.
- Only the 40 sampled cases were fetched (HTTP Range requests
  against the official S3 tar) and cached under `data/msd_task01/`,
  which is git-ignored. No MRI data is shipped in this repository;
  only aggregate and per-case metrics are.

## Method

Single-channel FLAIR, no learned parameters:

1. Robust per-case normalization: median/MAD z-score over non-zero
   (brain) voxels of that case only, then Gaussian smoothing
   (sigma = 1 voxel). No statistic is fit across cases.
2. Automatic seed, no label information: connected components of
   smoothed z > 1.5 with at least 50 voxels are scored by
   size × mean excess z; the seed is the bright, interior voxel
   (`min(z, 6) × sqrt(distance to component edge)`) of the winning
   component.
3. Grow: the seeded connected component of smoothed z > 1.35, plus
   capped hole filling (each filled hole at most
   max(100, 0.5 × predicted voxels)) for the necrotic core enclosed
   by edema.

The two thresholds (seed z > 1.5, grow z > 1.35) were selected on
the 10-case development split and then frozen for the 30-case
evaluation split. The NSCLC CT baseline's geodesic stopping radius
was tried first on the development split and under-segmented
(median Dice 0.405), so the stopping rule is modality-specific
even though the seeded region-growing structure is shared.

## Results

Dice is per-case whole-tumor Dice, `2|pred ∩ ref| / (|pred| + |ref|)`;
summaries are over cases. Quartiles use linear interpolation.

| Split | n | Median Dice | IQR | Mean | Range | Median abs. volume error | Seed inside reference |
|---|---|---|---|---|---|---|---|
| Development (thresholds selected here) | 10 | 0.817 | 0.759–0.896 | 0.753 | 0.186–0.909 | 26.8% | 10/10 |
| Evaluation (held out from tuning) | 30 | **0.866** | 0.727–0.916 | 0.813 | 0.490–0.957 | 15.7% | 30/30 |

Bootstrap 95% CI for the evaluation median (10,000 resamples of the
30 per-case values, seed 0): 0.754–0.909. The interval is wide, as
expected at n = 30.

Evaluation-split detail:

- Median recall 0.894, median precision 0.921.
- Median subregion recall: edema 0.82, non-enhancing tumor 0.95,
  enhancing tumor 0.95. These are recall of the whole-tumor mask
  against each subregion, not subregion Dice; the method does not
  separate tumor core from edema, so WT/TC/ET Dice in the BraTS
  sense is not available.
- 13/30 cases reach Dice ≥ 0.90; 5/30 fall below 0.70.
- Worst cases fail in opposite directions: BRATS_017 (Dice 0.490,
  recall 0.433, volume error −23%) is a low-contrast tumor the
  threshold mostly misses; BRATS_308 (Dice 0.555, precision 0.387,
  volume error +153%) is an intensity-scale outlier where the
  component leaks into non-tumor hyperintensity. BRATS_353
  (Dice 0.604, precision 0.456, volume error +97%) leaks similarly.
- Recorded median runtime on the evaluation split was 11.1 s/case
  end to end including NIfTI loading, on CPU.

Context, not measured here: published nnU-Net whole-tumor Dice on
BraTS/MSD is around 0.90. The classical method is competitive on
typical cases and clearly behind on the hard tail. For reference,
the semi-automatic seeded CT baseline in this repository reaches
median Dice 0.654 (IQR 0.492–0.718, 20 NSCLC cases).

## Leakage and validity notes

- Patient-level split: each case is one patient's volume, and the
  development/evaluation case sets are disjoint.
- No label information enters the segmenter: the seed is found from
  FLAIR hyperintensity alone, and it landed inside the reference
  whole tumor in 40/40 cases (checked after the fact).
- Normalization is per case; nothing is fit on the evaluation
  split or across cases.
- Thresholds were selected on the development split from the same
  dataset, so the evaluation split is held out from tuning but not
  from the dataset distribution. There is no external or
  cross-scanner validation, and no tuning log beyond the two frozen
  threshold values and the documented geodesic-rule failure
  (development median Dice 0.405, no per-case artifact shipped).
- Known duplicate cases BRATS_275–BRATS_294 were excluded before
  sampling; other near-duplicate patients across the BraTS
  2016/2017 pool cannot be ruled out from case IDs alone.
- Single FLAIR channel, whole tumor only, n = 30 evaluation cases,
  one random split. This is a classical feasibility baseline, not a
  learned model and not a clinical contour.

## Reproduce

```bash
pip install nibabel requests   # evaluation-only dependencies
python scripts/evaluate_brats_segmentation.py
```

This redraws the same 40 cases (seed 42), fetches any missing
volumes by HTTP Range into `data/msd_task01/` (git-ignored), and
rewrites `results/brats_segmentation_evaluation.json`. Runtime
dependencies of the segmenter itself are numpy and scipy (pinned in
`requirements.txt` / `pyproject.toml`).
