# Oncology Imaging Prognostic-Covariate Agent

[![CI](https://github.com/qh2162/oncology-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/qh2162/oncology-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

Author: Qiao Huang (qh2162)

Companion repositories:
[medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval)
(VLM perception vs measured ground truth),
[procova-simulation](https://github.com/qh2162/procova-simulation)
(trial sample-size value of the prognostic score), and
[medical-vlm-finetune](https://github.com/qh2162/medical-vlm-finetune)
(medical VLM fine-tuning companion).

Technical overview tying all three projects together:
[`docs/technical_overview.md`](docs/technical_overview.md).

An end-to-end research demo: a Gemini function-calling agent drives
deterministic tools that extract radiomics features live from CT + RTSTRUCT
DICOM, score the patient with ridge-Cox prognostic models, place the scores
in cohort context, and produce a structured English report.

**Core idea.** The LLM does not guess risk. A cohort-trained statistical
model computes it; the agent orchestrates tools and explains the numbers.
That division — *the Cox model calculates, the agent communicates* — is what
makes the output usable as a pre-specified prognostic covariate in a
clinical trial, where a locked, validated method is required and LLM
intuition is not acceptable.

Data: [TCIA NSCLC-Radiomics](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI)
(422 non-small-cell lung cancer patients, CT + RTSTRUCT + survival).
Research demo on public data. **Not clinical advice.**

## Contents

- [Architecture](#architecture)
- [Results (cohort modeling, n=422, 373 events)](#results-cohort-modeling-n422-373-events)
- [Installation](#installation)
- [Quickstart](#quickstart)
- [Reproducibility](#reproducibility)
- [Demo recording](#demo-recording)
- [Repository layout](#repository-layout)
- [Data availability](#data-availability)
- [Ethics and intended use](#ethics-and-intended-use)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

## Architecture

```mermaid
flowchart LR
    U[User: analyze LUNG1-001] --> A[Gemini agent<br/>function calling]
    A -->|load_patient| T1[Clinical table<br/>outcome withheld]
    A -->|extract_features_from_dicom| T2[CT + RTSTRUCT DICOM<br/>46 radiomics features]
    A -->|cox_risk_score| T3[Ridge-Cox models<br/>clinical vs clinical+imaging]
    A -->|cohort_percentile| T4[422-case cohort<br/>distributions]
    A -->|segment_tumor_auto optional| T6[Classical seeded segmenter<br/>Dice QC vs RTSTRUCT]
    A -->|generate_report| T5[Report scaffold<br/>sections + caveats]
    T1 --> A
    T2 --> A
    T3 --> A
    T4 --> A
    T5 --> A
    T6 --> A
    A --> R[Structured English report]
```

*Figure 1: Agent architecture. The Gemini function-calling agent
orchestrates deterministic tools (clinical loading with the outcome
withheld, live DICOM radiomics extraction, ridge-Cox scoring, cohort
percentiles, optional segmentation QC, and a report scaffold); the Cox
model computes the risk numbers and the agent communicates them in a
structured English report.*

Tools enforce their own prerequisites and return errors the model can
recover from. Survival outcomes are never returned to the agent.

## Results (cohort modeling, n=422, 373 events)

Ridge-penalized Cox models, 5-fold cross-validation (lambda by inner CV;
median imputation, 1/99% clipping, standardization fit on training folds
only). Full detail: [`results/modeling_results.json`](results/modeling_results.json).

| Model | Features | CV C-index (mean ± sd) | Pooled OOF |
|---|---|---|---|
| Clinical only | 5 (age, T, N, M, sex) | 0.554 ± 0.027 | 0.550 |
| Imaging only | 46 radiomics | 0.597 ± 0.031 | 0.597 |
| Clinical + imaging | 51 | **0.608 ± 0.029** | 0.606 |

Historical fold-mean C-indices are 0.554 (clinical) and 0.608
(clinical + imaging), a paired fold gain of +0.054 ± 0.029; pooled OOF
values are 0.550 and 0.606 in this protocol. C-index 0.5 is chance, so
the internal signal is modest. This historical gain must be read with the
volume-centered update below: pooled OOF clinical 0.5496, log-volume
alone 0.6070, clinical + log-volume 0.5975, and clinical + radiomics
0.6064; radiomics beyond clinical + log-volume is not established
(M5-M3 +0.0088, 95% CI [-0.016, 0.034], conditional on fixed OOF
predictions). Externally, the imaging gain did not replicate
(delta -0.023, CI includes 0), and locked absolute risks overpredicted
mortality by 2.1-2.8x in the later re-analysis.

Cohort flow: the source table contains 422 patients from TCIA
NSCLC-Radiomics. The modeling code deduplicates by `PatientID`
(keeping the last row), drops rows with missing survival time or event
status, and drops non-positive survival times; in this cohort those
rules excluded no one (0 duplicate IDs, 0 missing, 0 non-positive), so
all 422 were analyzed: 373 events and 49 censored. No other exclusion
was applied.

### Why it matters: prognostic covariate adjustment

If a baseline prognostic score correlates with outcome at ρ, adjusting for
it as a pre-specified covariate scales residual variance by roughly
(1 − ρ²), so the required trial sample size scales the same way.
**C-index is not ρ** and does not determine it; the rows below are
assumption-based scenarios, not estimates derived from the C-index gain.

| Assumed ρ (clinical) | Assumed ρ (clinical+imaging) | Relative sample size | Approx. saving |
|---|---|---|---|
| 0.2 | 0.3 | 0.948 | 5.2% |
| 0.3 | 0.4 | 0.923 | 7.7% |
| 0.3 | 0.5 | 0.824 | 17.6% |
| 0.4 | 0.5 | 0.893 | 10.7% |
| 0.4 | 0.6 | 0.762 | 23.8% |

These are conditional simulation scenarios under assumed correlations,
not demonstrated savings from this score. Any realized saving would
require a locked score that transports to the trial population; external
non-replication and the volume-centered result mean an imaging-specific
saving is not established here. The randomized trial itself stays intact;
nothing here replaces a control arm.

### PyRadiomics-standard comparison

The custom 46 features were re-extracted with PyRadiomics 3.0.1
(Python 3.11; 107 original-image features, binWidth 25 HU, 1 mm isotropic
resampling) for all 422 patients and modeled with the identical protocol
(same folds). Standard features perform essentially the same:

| Model | Custom features | PyRadiomics features |
|---|---|---|
| Imaging only | 0.597 ± 0.031 | 0.603 ± 0.018 |
| Clinical + imaging | 0.608 ± 0.029 | 0.608 ± 0.016 |

Historical fold-mean gain over clinical-only is +0.054 for both feature
sets, so the custom extraction is not obviously inflating that historical
contrast. It does not establish radiomics beyond tumor volume (see the
volume-centered update). Detail:
[`results/pyradiomics_comparison.md`](results/pyradiomics_comparison.md).
Wavelet/LoG filtered features remain untested.

### External validation (locked model, no refitting)

The locked Cox models were applied unchanged to TCIA NSCLC Radiogenomics
(144 patients with DICOM SEG segmentation, 51 deaths; CC BY 3.0, no
application). Honest result: **the imaging gain does not replicate in this
cohort.**

| Model | Internal 5-fold CV, n=422 (373 events), mean ± fold sd | External locked model, n=144 (51 deaths), 95% CI |
|---|---|---|
| Clinical only | 0.554 ± 0.027 | 0.660 (0.578–0.737) |
| Imaging only | 0.597 ± 0.031 | — (not a locked model; not evaluated externally) |
| Clinical + imaging | 0.608 ± 0.029 | 0.637 (0.551–0.722) |
| Delta (clinical + imaging − clinical) | +0.054 | −0.023 (−0.111 to +0.072) |

External CIs are patient-level bootstrap intervals (2,000 replicates;
paired bootstrap for the delta, with 69.9% of replicates ≤ 0). No
bootstrap p-value is reported in the result files, so none is quoted
here. Case-mix differs sharply: the external cohort is early-stage
surgical (N0 115/144, median tumor volume 8.1 cm³) versus the advanced
radiotherapy training cohort (88% deaths, median volume 60.8 cm³), so many
imaging inputs fall outside the training range while stage separates
better. At n=144 with 51 deaths, power to detect a small discrimination
gain is limited: the delta CI includes 0 and extends to +0.072, so the
external result is directional evidence against a large transported
gain, not proof of no effect — harm is not established, but benefit is
not demonstrated externally. Detail:
[`results/external_validation.md`](results/external_validation.md).

#### Adaptation follow-up (v2)

Prespecified domain-adaptation strategies were then tested without
leaking test outcomes (adaptation estimated in external training folds
only; all strategies reported). Shift is extreme: an imaging-only domain
classifier separates the cohorts at AUC 0.986, and median feature PSI is
1.48 (imaging) vs 0.13 (clinical). Headline strategy values below are
repeat-mean CV estimates, while delta CIs in the result file come from a
single OOF score set; the two estimands should not be mixed. **No
imaging adaptation strategy beats locked clinical-only (0.660)
externally**: quantile harmonization 0.627,
tighter winsorizing 0.627–0.631, imaging refit with locked clinical
offset 0.648, prior-centered transfer refit 0.655 (a tie), pooled
training 0.599–0.620; imaging refit within the external cohort reaches
only 0.580 CV vs 0.671 for the diagnostic clinical-only refit (a refit,
not a locked-model adaptation, so it does not contradict the preceding
sentence). Recalibration estimated on the external cohort can align
absolute risk there (predicted 2-year mortality 0.551 locked vs 0.203
recalibrated, observed 0.205; calibration slope 1.86 → 0.96), but that
is refitting in the target cohort, not calibration transport, and it
cannot change discrimination. The imaging discrimination gain was not
demonstrated externally. Detail:
[`results/external_validation.md`](results/external_validation.md) (v2
section) and
[`results/external_validation_adaptation.json`](results/external_validation_adaptation.json).

### Volume-centered update (2026-12-31)

A later volume-centered re-analysis is summarized in
[`results/volume_centered_summary.md`](results/volume_centered_summary.md)
(machine-readable: `results/volume_centered_summary.json`). Internal
pooled OOF C (n=422): clinical 0.5496, log-volume alone 0.6070,
clinical + log-volume 0.5975, clinical + 46-feature radiomics 0.6064.
Radiomics beyond clinical + log-volume is not established
(M5 vs M3 +0.0088, 95% CI [-0.016, 0.034], from a bootstrap
conditional on fixed out-of-fold predictions, so full retraining
variability is not captured); log-volume alone showed similar
observed discrimination to clinical + radiomics (not an equivalence
finding). In the previously exposed
external re-analysis (n=144, 51 deaths; not untouched confirmatory
validation) no imaging increment is demonstrated (M5 vs M3 -0.007
[-0.052, 0.041]) and every locked model overpredicts mortality by
2.1-2.8x. In the conditional PROCOVA v2 simulation, the radiomics
estimated adjustment advantage was 1 patient (603 vs 604 required N)
under the no-incremental-imaging scenario (a conditional simulation
estimate). These results bound the imaging claim and do not replace
the historical numbers above.

### Contrast cases (in-sample illustrations; see `examples/`)

Both patients are members of the 422-patient training cohort. The locked
model was fit on all 422 patients including them, and cohort percentiles
include the patient being scored. These are in-sample illustrations of
score movement, not validation cases; withheld outcomes are shown only as
historical context.

- **LUNG1-001** (78.7y, stage IIIb): clinical-only percentile 98.3 →
  clinical+imaging **75.6**. Imaging revises an extreme clinical risk
  judgment down by 22.7 points. (Withheld outcome: survived 2,165 days.)
- **LUNG1-091** (76.4y, stage IIIa, tumor 441 cm³): clinical-only 90.0 →
  clinical+imaging **100** (highest in cohort). Imaging revises risk up.
  (Withheld outcome: survived 258 days.)

### Automatic segmentation feasibility (classical baseline)

Can the agent segment the tumor itself instead of using the provided
RTSTRUCT contour, on CPU only? A classical **semi-automatic** baseline
(seeded geodesic region growing; prior information is exactly one seed
point inside the tumor, simulating a clinician click) reaches
**median Dice 0.654 (IQR 0.492-0.718, mean 0.616)** against RTSTRUCT on
20 volume-rank-stratified cases spanning 0.85-676 cm3, at ~3 s/case,
with median absolute
volume error 25%. Worst cases (Dice 0.25-0.50) are mostly multifocal
disease (a single seed cannot recover satellite lesions) and leakage
where tumor broadly contacts mediastinum/chest wall at identical HU.
The radius-prior form was revised after failure analysis on this same
20-case sample (median Dice 0.597 → 0.654), so 0.654 is a
tuned-on-sample feasibility number, not an unbiased held-out estimate.
The seed is derived from the reference mask (centroid-nearest solid
voxel), which is stronger prior information than an unaided clinician
click, and the reference is the union of all GTVs, which a single seed
structurally cannot recover for multifocal disease. Plain HU
thresholding + connected components was tried first and fails
catastrophically (soft tissue is one giant component; Dice <0.2).
Pretrained learned options were assessed but not run: the in-domain
nnU-Net (MIC-DKFZ, CV Dice 0.650) was trained on this cohort, so
evaluating it here would be in-sample; MONAI has no lung-tumor
segmentation bundle; MedSAM needs per-slice box prompts and is
GPU-oriented. The segmenter is exposed as the optional agent tool
`segment_tumor_auto` for QC with fallback to the provided mask. All
reported prognostic C-indices used **provided masks** for the radiomics
features — RTSTRUCT contours internally and DICOM SEG externally — never
the automatic segmentations. The sensitivity of the C-index to
substituting automatic masks (tuned-on-sample median Dice 0.654, median
absolute volume error 25%) was not measured, so no error-propagation estimate from
segmentation error to prognostic performance can be quoted from the
existing results. Detail:
[`results/segmentation_evaluation.md`](results/segmentation_evaluation.md).

### Cross-modality check: brain MRI whole tumor (BraTS/MSD)

Does the seeded region-growing idea transfer to MRI, where the seed
must be found automatically? On the Medical Segmentation Decathlon
Task01_BrainTumour (BraTS 2016/2017 subset, CC BY-SA 4.0, public
download; 40 of 484 labelled cases fetched by HTTP Range, seed 42,
duplicates BRATS_275-294 excluded), a fully automatic FLAIR variant
(robust median/MAD z-score; seed = bright interior voxel of the best
z > 1.5 hyperintense component; grow the seeded z > 1.35 component;
thresholds selected on 10 development cases, then frozen; no separate
tuning log is shipped) reaches **median whole-tumor Dice 0.866
(IQR 0.727-0.916, mean 0.813)** on the 30 evaluation cases held out
from threshold selection (bootstrap 95% CI for the median
0.754-0.909), with the automatic seed inside the
reference whole tumor in 30/30 cases, median absolute volume error
15.7%, and a recorded median runtime of 11.1 s/case end to end
including NIfTI loading, on CPU. Median recall by subregion:
edema 0.82, non-enhancing tumor 0.95, enhancing tumor 0.95 — the
edema margin is the weak part, as expected for a FLAIR threshold.
The two evaluation cases below Dice 0.60 fail in opposite directions:
BRATS_017 (Dice 0.490, recall 0.433) is a low-contrast tumor the
threshold mostly misses, and BRATS_308 (Dice 0.555, precision 0.387,
volume overestimated by 153%) is an intensity-scale outlier where
the component leaks. 13/30 evaluation cases reach Dice >= 0.90 and
5/30 fall below 0.70, so the median hides a hard tail. Two honest
contrasts: the CT baseline's geodesic stopping radius did **not**
transfer (development median Dice 0.405, severe under-segmentation —
FLAIR edema has no step edge at a consistent geodesic distance), so
the stopping rule is modality-specific even though the seeded
structure is shared; and published nnU-Net whole-tumor Dice on
BraTS/MSD is around 0.90 (literature context, not measured here), so
the classical method is competitive on typical cases but clearly
behind on the hard tail.

![Per-case whole-tumor Dice on the 10 development and 30 evaluation MSD Task01 cases (medians 0.817 and 0.866, dashed line at the nnU-Net literature level of about 0.90), beside median evaluation subregion recall: edema 0.82, non-enhancing 0.95, enhancing 0.95.](figures/brats_dice.png)

Detail:
[`results/brats_segmentation_evaluation.md`](results/brats_segmentation_evaluation.md)
and per-case metrics in
[`results/brats_segmentation_evaluation.json`](results/brats_segmentation_evaluation.json);
reproduce with `scripts/evaluate_brats_segmentation.py` (needs
`pip install nibabel requests`; data cached under
`data/msd_task01/`, git-ignored, no MRI data shipped).

### Cross-cancer check: soft-tissue sarcoma lung metastasis (MRI)

Does the radiomics approach carry signal in a different cancer,
modality, and endpoint? On TCIA Soft-tissue-Sarcoma (51 extremity
sarcoma patients, CC BY 3.0, public download; T2 fat-suppressed or
STIR MRI with expert GTV_Mass contours; endpoint lung metastasis
development, 19/51 — a binary outcome, not survival), the analogous
46 shape/first-order/GLCM features (MRI robust z-score normalization
in place of Hounsfield units) in ridge-penalized logistic regression
give leave-one-out AUC **0.508 (95% CI 0.347-0.671)** imaging-only and
**0.520 (0.361-0.684)** clinical+imaging, versus **0.628
(0.470-0.777)** for clinical variables alone (age, sex, grade, site);
adding imaging changes AUC by -0.109 (CI -0.266 to +0.045). Repeated
stratified 5-fold AUC medians are clinical 0.672, imaging 0.556, and
clinical+imaging 0.582. Headline lambda=10 was pre-specified in the
analysis script, but no dated protocol is shipped and ranking is
lambda-sensitive (clinical LOO AUC 0.648 at lambda 0.1/1, 0.628 at 10,
0.442 at 100); imaging-only remains at or below 0.52 across that grid.
Outcomes are not shipped, so these AUCs cannot be recomputed from the
repository artifact alone.
The one clear imaging signal is tumor size itself: volume alone has
AUC 0.694 (median 426 vs 292 cm3 by outcome), and a post-hoc
clinical + log-volume model reaches 0.674 (0.520-0.815) — labeled
post-hoc because the volume check motivated it. Read plainly: at
n=51 the full feature set dilutes a size-concentrated signal instead
of adding to it, the opposite of the NSCLC result at n=422; whether
that is sample size, modality, or endpoint cannot be separated here.
The locked NSCLC Cox score was deliberately not transported — its
intensity features are Hounsfield-unit based, its T/N/M inputs do not
exist in this cohort, and it predicts overall survival, not lung
metastasis. Detail:
[`results/sarcoma_cross_cancer_evaluation.json`](results/sarcoma_cross_cancer_evaluation.json),
reproduce with `scripts/evaluate_sarcoma_cross_cancer.py` (needs
`pip install openpyxl`; data cached under `data/soft_tissue_sarcoma/`,
git-ignored).

## Installation

Requires Python 3.11 or newer.

```bash
git clone https://github.com/qh2162/oncology-agent.git
cd oncology-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # runtime deps, pinned (see pyproject.toml)
pip install -r requirements-dev.txt    # optional: pytest + ruff for tests/lint
```

Verify the install offline (no API key, no data download):

```bash
./reproduce.sh
```

## Quickstart

The end-to-end demo additionally needs a local TCIA NSCLC-Radiomics
download (see [`data/README.md`](data/README.md) for the expected layout)
and your own Gemini API key:

```bash
export GEMINI_API_KEY=<your-api-key>            # your own Gemini API key
python3 demo.py --data-root /path/to/nsclc-radiomics LUNG1-001 LUNG1-091
```

Outputs: console tool-call trace, `examples/transcript_<PatientID>.md`
(full audit record), `examples/report_<PatientID>.md`.

## Reproducibility

- **One command, offline:** `./reproduce.sh` checks quoted numbers
  against the committed `results/*.json` files (including volume-centered,
  BraTS per-case, and sarcoma aggregate headlines),
  scores a synthetic patient with the locked models in
  `models/cox_models.json`, checks the tool declarations, runs a
  synthetic segmentation check (skipped gracefully if scikit-image is
  absent), and runs the test suite when pytest is installed. It needs
  no secrets, no network, and no DICOM; the live Gemini demo is skipped
  with an explanatory message.
- **Model provenance:** [`docs/model_provenance.md`](docs/model_provenance.md)
  identifies the two executed Cox models (clinical and
  clinical+imaging in `models/cox_models.json`), their preprocessing,
  coefficients, and reference distributions, reconciles them with the
  Phase 4B-0 locked M1/M5 models (numerically identical; M2/M3/M7 are
  not shipped or executed), and lists the missing provenance evidence.
  `python3 scripts/verify_model_integrity.py` checks the shipped
  assets against the SHA-256 manifest in `models/model_manifest.json`.
- **Tests and lint:** `python3 -m pytest tests/ -q` and `ruff check .`
  (configuration in `pyproject.toml`); both run in CI on Python 3.11
  and 3.12 for every push and pull request.
- **Pinned environment:** runtime and dev dependencies are pinned to
  exact versions in `requirements.txt` / `requirements-dev.txt` and
  mirrored in `pyproject.toml` (numpy 1.26.4, scipy 1.11.4,
  scikit-image 0.22.0, pydicom 2.4.4; pytest 8.3.4, ruff 0.8.4).
- **Seeds:** cohort modeling used 5-fold cross-validation with outer
  seed 42 and inner (lambda-selection) seed 123, stratified on the event
  indicator; the PyRadiomics comparison reused the identical folds and
  seeds. External-validation confidence intervals are patient-level
  bootstrap with 2,000 replicates. Seeds and protocols are recorded in
  `results/modeling_results.json` and
  `results/pyradiomics_comparison.json`. The shipped Cox scoring path
  itself is deterministic (no randomness at inference time).
- **Scope:** the offline check reproduces the *reported numbers from the
  committed result files* and the locked-model scoring behavior.
  Re-deriving the cohort models from raw DICOM requires the TCIA
  download (see Data availability); patient DICOM is not redistributed
  here.

## Demo recording

A real terminal recording of the two contrast cases is shipped as an
asciinema cast: [`examples/demo.cast`](examples/demo.cast)
(recorded 2026-12-21; playback: `asciinema play examples/demo.cast`).
The cases were run as separate commands with a 75-second pause between
them to stay within the Gemini free-tier rate limit; the cast's 2-second
idle-time limit compresses that pause in playback. The API key was
supplied via the `GEMINI_API_KEY` environment variable and does not
appear in the recording. Plain-text capture of the same run:
[`examples/demo_terminal_capture.txt`](examples/demo_terminal_capture.txt).
Narration and shot list for a 3-minute walkthrough:
[`docs/demo_script.md`](docs/demo_script.md) and
[`docs/demo_storyboard.md`](docs/demo_storyboard.md); annotated
transcript: [`examples/demo_transcript_annotated.md`](examples/demo_transcript_annotated.md).

## Repository layout

```
demo.py                     end-to-end demo entry point
oncology_agent/
  agent.py                  function-calling loop + transcript
  tools.py                  agent tools with prerequisite checks
  dicom_features.py         live CT+RTSTRUCT radiomics extraction (46 features)
  segmentation.py           classical seeded tumor segmenter (semi-automatic)
  mri_segmentation.py       classical FLAIR whole-tumor segmenter (automatic)
  cox.py                    ridge-Cox scoring from exported model JSON
  gemini_client.py          Gemini client (API key from environment)
  config.py                 data/model path resolution
models/
  cox_models.json           trained coefficients + cohort risk distributions
  cohort_feature_distributions.json
  model_manifest.json       SHA-256 integrity manifest for shipped assets
docs/model_provenance.md    executed-model provenance and reconciliation
scripts/verify_model_integrity.py  offline model-asset integrity check
results/                    modeling, PyRadiomics, external validation, segmentation
scripts/                    evaluation scripts (e.g. segmentation Dice)
docs/                       3-minute demo script and storyboard
examples/                   demo cast + terminal capture, transcripts, reports
data/README.md              how to obtain and lay out the TCIA data
tests/                      unit + smoke tests (no network, no DICOM)
scripts/reproduce_offline.py  offline number/behavior verification
reproduce.sh                one-command offline reproduction
pyproject.toml              package metadata, pinned deps, ruff/pytest config
NOTICE.md                   data licenses and attribution (see License)
.github/workflows/ci.yml    CI: ruff + pytest + reproduce.sh (Python 3.11/3.12)
```

No patient DICOM and no credentials are included in this repository.

## Data availability

No source images, masks or contours, DICOM/NIfTI files, or clinical
tables are redistributed in this repository. Numeric derivatives
keyed by the source datasets' own public pseudo-identifiers are
shipped (see below and [`NOTICE.md`](NOTICE.md) for the license that
covers each one). The training cohort is
the public TCIA **NSCLC-Radiomics** collection
(https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI, CC BY-NC 3.0): 422
patients with CT + RTSTRUCT series and a clinical/survival table; see
[`data/README.md`](data/README.md) for download and local layout. The
external-validation cohort is TCIA **NSCLC Radiogenomics** (144 patients
with DICOM SEG segmentation, CC BY 3.0). The MRI segmentation check
uses the Medical Segmentation Decathlon **Task01_BrainTumour**
(BraTS 2016/2017 subset, CC BY-SA 4.0, http://medicaldecathlon.com/);
per-case metrics keyed by `BRATS_###` pseudo-identifiers are shipped
here (`results/brats_segmentation_evaluation.json` and
`figures/brats_dice.png`, shared under CC BY-SA 4.0), with no MRI
images or label masks. The
cross-cancer check uses TCIA **Soft-tissue-Sarcoma** (51 patients,
https://doi.org/10.7937/K9/TCIA.2015.7GO2GSKS, CC BY 3.0); only
aggregate metrics, per-patient model predictions, and per-patient
extraction metadata keyed by `STS_###` pseudo-identifiers are
shipped, with no images, contours, clinical values, or outcomes.
Other derived artifacts shipped here are locked Cox coefficients and cohort risk
distributions (`models/`), cohort feature distributions, and summary
result tables (`results/`). Example transcripts/reports under
`examples/` show model outputs for two public-cohort cases
(`LUNG1-001`, `LUNG1-091`).

## Ethics and intended use

- Research demonstration on public, de-identified data. **Not a medical
  device and not clinical advice**; outputs must not be used for
  diagnosis, prognosis, or treatment decisions for any individual.
- Survival outcomes are withheld from the agent by construction. The
  default, authoritative output is a deterministic evidence report
  assembled in code from the tool outputs: tools run in code, no model
  is called, and mandatory caveats (modest discrimination, failed
  external transport, scenario-based sample-size math) plus the
  input-quality disclosure are emitted by code, not requested in a
  prompt. Model narrative is optional research commentary, disabled by
  default (`llm_commentary=True` to enable); when enabled it is
  appended after the deterministic report under a non-authoritative
  heading and never replaces it. Commentary is gated in code: every
  number must be label-bound to the tool field it reports (a
  percentile cannot be rewritten as a probability, swapped model
  values are rejected), required sections and caveats must be present,
  and treatment recommendations, unsupported clinical-validity /
  treatment-benefit / anatomical-finding / prognosis claims, and
  survival-time speculation are rejected. Commentary that still fails
  after bounded re-prompts is omitted, leaving the deterministic
  report only (`on_validation_failure="fail_closed"` raises instead).
  Residual risk: lexical validation does not guarantee semantic
  factuality -- a false qualitative claim phrased to avoid every
  pattern can pass the commentary gate. That is why commentary is off
  by default and non-authoritative when on; the deterministic report
  is the guarantee, the gate is a filter, not a proof of meaning.
- The intended use of a score like this is as a pre-specified prognostic
  covariate inside a randomized trial analysis, with a locked model
  validated in a matching population — which the external-validation
  failure above shows has not been established here.
- If you run the demo, use your own Gemini API key via the
  `GEMINI_API_KEY` environment variable; never commit credentials or
  patient data (see [`CONTRIBUTING.md`](CONTRIBUTING.md)).

## Limitations

- Imaging features in the agent are a **custom extraction** (shape 10,
  first-order intensity 24, GLCM texture 12 from the GTV mask rasterized
  from RTSTRUCT contours), shared between cohort training and live
  extraction. A PyRadiomics-standard re-extraction gives essentially the
  same C-index (above), but live agent values are not PyRadiomics output.
- Predictive power is modest (historical fold-mean CV C-index 0.608;
  pooled OOF 0.6064 in the volume-centered protocol). External validation on an
  early-stage surgical cohort did **not** replicate the imaging gain
  (delta −0.023, CI includes 0), and no prespecified domain-adaptation
  strategy (harmonization, winsorizing, transfer refit, pooling)
  recovered an external imaging benefit; transportability across
  case-mix is unproven, and absolute risks require recalibration in a
  new population (locked 2-year mortality overpredicted ~2.7×). The
  external sample (n=144, 51 deaths) also bounds what can be resolved:
  a small transported gain cannot be ruled out. Failure attribution
  from the adaptation follow-up points to case-mix shift and a weak
  imaging signal in the early-stage cohort rather than calibration
  alone, since recalibration fixed absolute risk without recovering
  discrimination. Apparent (in-sample) performance is not quoted as evidence.
- **C-index ≠ ρ**: sample-size rows are labeled scenarios under assumed
  correlations, not derived savings.
- Cohort compatibility, measured on the historical 422-participant
  research cohort: the current validated extraction accepts 421/422
  cases. The one rejected case has a duplicate slice position and is
  rejected conservatively, with no special-case exception; its
  identity in-plane orientation (a descending slice stack,
  diag(1, 1, -1) in direction terms) is not the reason for rejection,
  and it does not extract or score through the current pathway. Among
  the 421 accepted extraction cases, masks agree with the historical
  reconstruction at voxel level in every case (Dice 1.0, voxel counts
  exact), and Cox scores agree with the historical scores to four
  decimal places (clinical delta 0; combined-model maximum unrounded
  delta 1.93e-8). Four accepted cases are flagged for slice gaps
  (28 gaps in total); gaps are flagged in extraction metadata, not
  rejected, but volume-type features for those cases run slightly
  low. DICOM geometry is validated before extraction (orientation
  basis, slice positions/spacing, contour plane/reference/type);
  contours are projected through the orientation basis. Non-identity
  in-plane orientation acquisitions -- none in the training cohort --
  extract for research/QC and are flagged in metadata, but Cox
  scoring rejects them until feature compatibility with the
  identity-orientation training data is established.
- Scoring enforces an input-completeness contract: only complete
  input, age-only missing, or T-stage-only missing is scored (at most
  1 of 51 combined-model features median-imputed, matching the
  training missingness: age 22/422, T 1/422, N/M/gender 0). N/M/gender
  missing, joint age+T missing, and any missing imaging feature --
  including a wholly missing GLCM block (the extractor's tiny-mask
  case) -- are rejected rather than scored. Invalid-present values
  (e.g. age "70 years", "inf", gender "unknown") are likewise rejected,
  never treated as missing and imputed. Every score and report
  carries a deterministic disclosure naming each imputed and clipped
  feature, and a missing M stage is reported as missing (not M0) in
  the rejection, since training-median imputation would use the same
  model input as observed M0.
- Legacy stage codes T=5, N=4, and M=3 occur in the training cohort;
  their meanings are lost/unknown in the source data dictionary and
  are not reinterpreted as severity. They are accepted exactly as
  training handled them -- M source codes 0/1/3 binarized M-positive,
  T=5/N=4 absorbed by preprocessor 1/99% clipping (clip_hi T=4.0,
  N=3.0) -- and every such score carries a deterministic disclosure
  labeling the code meaning-unknown legacy coding with that handling.
  Other out-of-range codes (T>=6, N>=5, M=2 or M>=4, negatives,
  non-integers, non-numeric) are rejected. At clinical-table
  ingestion only, the source table's exact ``NA`` missing token in
  numeric age/T/N/M columns is translated to legitimately missing
  (then gated/disclosed by the completeness contract above); no
  other missing token is translated. With extraction at
  421/422 (above) and this training-aligned clinical validation,
  end-to-end extract-and-score coverage of the historical cohort is
  421/422.
- The classical CT segmenter is semi-automatic (reference-mask-derived
  seed point), tuned-on-sample median Dice 0.654 (0.597 before failure-
  analysis revision on the same 20 cases) with worst cases ~0.25
  (multifocal disease, soft-tissue
  leakage); it is a QC/feasibility aid, not a clinical contour, and its
  masks do not feed the Cox model. The automatic FLAIR variant
  (median whole-tumor Dice 0.866 on 30 MSD/BraTS cases) fails on
  low-contrast tumors and intensity-scale outliers (worst Dice ~0.49);
  thresholds were selected on a 10-case development split from the
  same dataset, so the evaluation split is held out from tuning but
  not from the dataset distribution.
- The cross-cancer sarcoma check is n=51 with 19 events, so its AUC
  intervals are wide; T2FS and STIR are pooled, the binary endpoint
  ignores follow-up duration, headline lambda ranking is sensitive to
  lambda, outcomes are not shipped for recomputation, and the clinical +
  log-volume model is post-hoc. It shows the full feature set does not transport at this
  sample size, not that sarcoma MRI carries no prognostic signal
  (tumor volume alone: AUC 0.694).
- Research demo on public data. Not a medical device, not clinical advice.

## Citation

If you use this software, please cite it (see also
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{huang_oncology_agent_2026,
  author  = {Huang, Qiao},
  title   = {Oncology Imaging Prognostic-Covariate Agent},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/qh2162/oncology-agent},
  license = {MIT}
}
```

Please also cite the TCIA NSCLC-Radiomics dataset
(https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI) if you use the data.

## License

The software code is MIT-licensed — see [`LICENSE`](LICENSE). The
source datasets remain under their own licenses, and the MIT License
does not cover the data-derived result files designated in
[`NOTICE.md`](NOTICE.md): MSD Task01_BrainTumour derivatives
(`results/brats_segmentation_evaluation.json`,
`results/brats_segmentation_evaluation.md`, and
`figures/brats_dice.png`) are shared under CC BY-SA 4.0; TCIA
Soft-tissue-Sarcoma (CC BY 3.0), NSCLC Radiogenomics (CC BY 3.0), and
NSCLC-Radiomics (CC BY-NC 3.0, including its non-commercial
restriction for data-derived material) derivatives are shared with
the attribution in `NOTICE.md` under their respective terms.
