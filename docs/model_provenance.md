# Model provenance: what the agent actually executes

Recorded 2026-12-31. This document identifies the shipped Cox models,
their preprocessing, feature schemas, coefficients, and reference
distributions, and reconciles them with the historical modeling
results and the Phase 4B-0 locked models. It changes no model asset:
`models/cox_models.json` and `models/cohort_feature_distributions.json`
are byte-identical to the versions first committed on 2026-12-21.
Machine-readable companion: `models/model_manifest.json`.
Verification: `python3 scripts/verify_model_integrity.py`
(standard library only, no network, no refitting).

## The executed models

The agent executes exactly one model file, resolved in code, not by
configuration search:

- `oncology_agent/config.py`: `Paths.resolve()` sets
  `cox_models_json = REPO_ROOT / "models" / "cox_models.json"` and
  `cohort_distributions_json = REPO_ROOT / "models" /
  "cohort_feature_distributions.json"` unconditionally; `--data-root`
  and `$ONCOLOGY_DATA_ROOT` move only the patient-data paths.
- `oncology_agent/tools.py`: `OncologyTools.__init__` constructs
  `CoxScorer(paths.cox_models_json)` and loads the cohort
  distributions for the `cohort_percentile` tool.
- `oncology_agent/cox.py`: `CoxScorer.score()` scores **both** models
  in the file on every call and returns both results plus
  `imaging_percentile_shift` (combined percentile minus clinical
  percentile).

The file contains two ridge-Cox models, both fit on the full TCIA
NSCLC-Radiomics cohort (n=422, 373 events; `generated_at`
2026-12-21T11:22:40-08:00; method recorded in the file as "ridge Cox
(Breslow), lambda by inner 5-fold CV pooled C-index; preprocessing
median-impute -> 1/99pct clip -> standardize, fit on full cohort"):

| Model | Features | Lambda | Inner-CV pooled C by lambda {0.1, 1, 10, 100, 1000} | Apparent (in-sample) C | Cohort score min / median / max |
|---|---:|---:|---|---:|---|
| `clinical` | 5 | 10 | 0.5453 / 0.5453 / 0.5453 / 0.5439 / 0.5390 | 0.563 | -0.596333 / 0.004026 / 0.399693 |
| `clinical_plus_imaging` | 51 (5 clinical + 46 imaging) | 1000 | 0.5786 / 0.5782 / 0.5840 / 0.5959 / 0.5993 | 0.6306 | -0.474509 / -0.014200 / 0.831809 |

What is **not** executed:

- **Imaging-only model.** `cv_c_index_reference` carries an
  imaging-only value (0.597), but no imaging-only coefficients are
  shipped; `CoxScorer` never scores it. The external-validation file
  says the same ("imaging_only_cv_only_not_locked").
- **Phase 4B-0 M2 (log-volume alone), M3 (clinical + log-volume), and
  M7 (clinical + PyRadiomics-107).** These were locked on 2026-12-29
  outside this repository (`phase4b0-lock-v1`) and are not shipped
  here, not loaded by the agent, and not scoreable through any tool.
  In particular, the agent cannot produce the clinical + log-volume
  score that the volume-centered analysis identifies as the parsimonious
  comparator; it produces only the clinical and clinical + 46-feature
  scores above.
- **Absolute risk.** The shipped file stores no baseline hazard or
  survival curve. Outputs are relative only: a linear-predictor risk
  score, its percentile within the 422 training-cohort scores, and
  `exp(score - cohort median)` as a hazard ratio versus the cohort
  median. Any absolute-risk or survival-probability number cannot
  come from this file.

## Preprocessing and scoring formula

For each model, in feature order (schema below), the scorer applies
the frozen training preprocessor stored in the file:

1. Missing/unparseable/non-finite input -> training `median`
   (flagged by name in `imputed_features`; missing M stage is missing,
   not M0).
2. Clip to [`clip_lo_1pct`, `clip_hi_99pct`] (flagged in
   `clipped_features`).
3. Standardize: `z = (clipped - mean) / sd`, where `mean`/`sd` are
   the full-cohort statistics of the median-imputed, clipped training
   values.
4. `risk_score = sum(beta_i * z_i)`. There is no intercept; a patient
   at the clipped training means scores 0.

Clinical encoding (`oncology_agent/cox.py: clinical_values`, matching
training): `age` in years; `T_stage`/`N_stage` as recorded integers;
`M_stage_binary` = 1 if recorded M > 0 else 0 (missing stays missing);
`gender_male` = 1 for "male", 0 for "female", missing otherwise.
Present-but-implausible clinical values (age outside (0, 120], T
outside integer 0-4, N outside integer 0-3, M outside integer 0-1)
are rejected before scoring.

Imaging features are the custom 46-feature extraction in
`oncology_agent/dicom_features.py`: 9 shape, 25 first-order intensity
(HU percentiles/moments/fractions), and 12 GLCM texture features, in
the order listed below. They are not PyRadiomics-standard features.

## Feature schema, coefficients, and preprocessor statistics

One row per combined-model feature, in executed order. The clinical
model uses rows 0-4 with its own coefficients; its preprocessor
statistics for those rows are identical to the combined model's
(verified exactly). Values are shown to 6 significant figures; the
JSON file is authoritative.

| # | Feature | Beta (clinical) | Beta (combined) | Median | Clip lo (1%) | Clip hi (99%) | Mean | SD |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | `age` | 0.174821 | 0.0502962 | 68.5834 | 44.5402 | 87.1065 | 68.0819 | 9.66038 |
| 1 | `T_stage` | 0.0181586 | -0.0249676 | 2 | 1 | 4 | 2.46919 | 1.11973 |
| 2 | `N_stage` | 0.0946225 | -0.000930465 | 2 | 0 | 3 | 1.34834 | 1.20405 |
| 3 | `M_stage_binary` | 0.00896956 | 0.00629463 | 0 | 0 | 0.79 | 0.00936019 | 0.0854806 |
| 4 | `gender_male` | 0.0873658 | 0.0284979 | 1 | 0 | 1 | 0.687204 | 0.463632 |
| 5 | `shape_voxel_count` | -- | 0.0247283 | 21237 | 508.11 | 170160 | 31802 | 33484.5 |
| 6 | `shape_volume_mm3` | -- | 0.0239854 | 60759.5 | 1453.71 | 481653 | 90586 | 94780.3 |
| 7 | `shape_volume_cm3` | -- | 0.0239854 | 60.7595 | 1.45371 | 481.653 | 90.586 | 94.7803 |
| 8 | `shape_extent_row_mm` | -- | 0.0204016 | 71.2891 | 15.625 | 139.033 | 72.4789 | 29.6254 |
| 9 | `shape_extent_col_mm` | -- | 0.0109385 | 78.6308 | 16.6016 | 181.705 | 81.4398 | 38.7684 |
| 10 | `shape_extent_slice_mm` | -- | 0.0143304 | 78 | 12.63 | 202.74 | 82.585 | 43.8329 |
| 11 | `shape_max_diameter_mm` | -- | 0.0152451 | 95.7246 | 18.1165 | 204 | 96.7714 | 44.0296 |
| 12 | `shape_surface_voxels` | -- | 0.0273199 | 7273 | 366.27 | 29778.9 | 8828.5 | 6684.32 |
| 13 | `shape_sphericity_proxy` | -- | -0.00186061 | 0.531075 | 0.313302 | 0.935482 | 0.553399 | 0.139365 |
| 14 | `fo_p0` | -- | 0.021456 | -966 | -1024 | -561.72 | -931.25 | 101.132 |
| 15 | `fo_p5` | -- | 0.00141082 | -392.5 | -935.158 | -8.21 | -395.182 | 242.678 |
| 16 | `fo_p10` | -- | -0.00133623 | -181 | -824.16 | 18 | -257.161 | 224.439 |
| 17 | `fo_p25` | -- | -0.00255659 | -24.5 | -639.375 | 50.95 | -92.6976 | 154.308 |
| 18 | `fo_p50` | -- | 0.00518576 | 18 | -345.08 | 73.58 | -3.55806 | 72.119 |
| 19 | `fo_p75` | -- | 0.0144717 | 41 | -68.37 | 102.58 | 39.653 | 28.2865 |
| 20 | `fo_p90` | -- | 0.0128065 | 60 | -5.089 | 190.246 | 66.6715 | 28.6015 |
| 21 | `fo_p95` | -- | 0.00305958 | 74.275 | 26.1 | 385.78 | 87.7062 | 49.0361 |
| 22 | `fo_p100` | -- | -0.00154425 | 349.5 | 84.26 | 2661.29 | 522.066 | 478.203 |
| 23 | `fo_mean` | -- | 0.00151323 | -25.687 | -354.773 | 69.0333 | -54.531 | 86.4336 |
| 24 | `fo_std` | -- | -0.00254243 | 158.345 | 45.5855 | 346.058 | 165.551 | 69.1529 |
| 25 | `fo_var` | -- | 0.00431422 | 25073.2 | 2078.42 | 119769 | 32189.5 | 25997.3 |
| 26 | `fo_iqr` | -- | 0.00642179 | 76.5 | 23.21 | 617.173 | 132.287 | 135.887 |
| 27 | `fo_range` | -- | -0.00637624 | 1294 | 846.57 | 3685.29 | 1452.49 | 502.79 |
| 28 | `fo_skewness` | -- | -0.000806274 | -2.40297 | -7.16042 | 2.3173 | -2.44192 | 1.63228 |
| 29 | `fo_kurtosis` | -- | 0.00928145 | 11.4127 | 1.58849 | 101.787 | 16.1764 | 16.7414 |
| 30 | `fo_energy` | -- | 0.0267847 | 4.28724e+08 | 3.0916e+07 | 7.21998e+09 | 9.06735e+08 | 1.25256e+09 |
| 31 | `fo_rms` | -- | 0.00306388 | 161.434 | 48.0235 | 476.658 | 184.244 | 93.2535 |
| 32 | `fo_entropy` | -- | -0.00301481 | 3.78419 | 2.09636 | 5.72892 | 3.88115 | 0.884626 |
| 33 | `fo_uniformity` | -- | 0.00439554 | 0.120232 | 0.021488 | 0.340712 | 0.129464 | 0.0726878 |
| 34 | `fo_frac_airlike` | -- | -0.000213166 | 0.148656 | 0.00879107 | 0.705967 | 0.197132 | 0.168104 |
| 35 | `fo_frac_fatlike` | -- | -0.0408397 | 0.183205 | 0.0364478 | 0.394258 | 0.187813 | 0.0793701 |
| 36 | `fo_frac_soft` | -- | -0.00471824 | 0.39278 | 0.0601061 | 0.780051 | 0.400149 | 0.17001 |
| 37 | `fo_frac_enhanced` | -- | 0.0301326 | 0.157762 | 0.0172816 | 0.749413 | 0.199967 | 0.147694 |
| 38 | `fo_frac_dense` | -- | 0.00502218 | 0.00306458 | 0 | 0.119219 | 0.0115271 | 0.0215528 |
| 39 | `glcm_contrast_mean` | -- | -0.00506124 | 7.58205 | 2.05306 | 20.5559 | 8.25454 | 3.91622 |
| 40 | `glcm_contrast_std` | -- | -0.0290003 | 3.85617 | 0.996406 | 11.3562 | 4.21808 | 2.14378 |
| 41 | `glcm_dissimilarity_mean` | -- | -0.00700246 | 1.34756 | 0.567642 | 2.57884 | 1.36753 | 0.425668 |
| 42 | `glcm_dissimilarity_std` | -- | -0.0204369 | 0.444853 | 0.135191 | 1.10212 | 0.498543 | 0.225722 |
| 43 | `glcm_homogeneity_mean` | -- | 0.00510508 | 0.66448 | 0.515981 | 0.838469 | 0.668775 | 0.0723963 |
| 44 | `glcm_homogeneity_std` | -- | -0.00913989 | 0.0946348 | 0.0301802 | 0.204307 | 0.101944 | 0.0425213 |
| 45 | `glcm_energy_mean` | -- | -0.00367288 | 0.435516 | 0.283863 | 0.732928 | 0.452533 | 0.101292 |
| 46 | `glcm_energy_std` | -- | -0.00181002 | 0.157767 | 0.0416653 | 0.312349 | 0.15721 | 0.0689041 |
| 47 | `glcm_correlation_mean` | -- | 0.0120698 | 0.627536 | 0.411857 | 0.820358 | 0.629942 | 0.0891034 |
| 48 | `glcm_correlation_std` | -- | -0.0111626 | 0.119938 | 0.0398859 | 0.265167 | 0.125486 | 0.0463149 |
| 49 | `glcm_ASM_mean` | -- | -0.00272766 | 0.217042 | 0.0865729 | 0.585136 | 0.245035 | 0.112773 |
| 50 | `glcm_ASM_std` | -- | -0.00500572 | 0.164575 | 0.0270138 | 0.388308 | 0.168113 | 0.0922975 |

## Reference distributions

Two reference distributions ship with the models:

1. **Cohort risk scores** (in `models/cox_models.json`): 422 scores
   per model, unlabeled, rounded to 6 decimals, in training-row
   order. Percentiles and the hazard-ratio denominator
   (`cohort_risk_median`, stored unrounded: clinical 0.0040260904,
   combined -0.0142004663) are computed against these. For a
   training-cohort member the percentile includes that patient.
2. **Cohort feature distributions**
   (`models/cohort_feature_distributions.json`, n=422, source recorded
   as "TCIA NSCLC-Radiomics cohort (unlabeled values)"): sorted values
   for 10 of the 46 imaging features, used by the `cohort_percentile`
   tool. Each distribution's median equals the combined model's
   preprocessor median for that feature exactly (verified).

| Feature | n | Min | Median | Max |
|---|---:|---:|---:|---:|
| `shape_volume_cm3` | 422 | 0.83044 | 60.7595 | 675.583 |
| `shape_max_diameter_mm` | 422 | 15.625 | 95.7246 | 303 |
| `shape_sphericity_proxy` | 422 | 0.294699 | 0.531075 | 1.03016 |
| `fo_mean` | 422 | -443.845 | -25.687 | 119.476 |
| `fo_std` | 422 | 30.7261 | 158.345 | 394.397 |
| `fo_entropy` | 422 | 1.70877 | 3.78419 | 5.81291 |
| `fo_frac_airlike` | 422 | 0.002035 | 0.148656 | 0.805369 |
| `fo_frac_soft` | 422 | 0.0134529 | 0.39278 | 0.868476 |
| `glcm_contrast_mean` | 422 | 1.33696 | 7.58205 | 37.4186 |
| `glcm_homogeneity_mean` | 422 | 0.476466 | 0.66448 | 0.945041 |

## Checksums

SHA-256 of the shipped assets and the result files they reconcile
against. `models/model_manifest.json` carries the same table in
machine-readable form; the verifier recomputes every hash.

| File | Bytes | SHA-256 |
|---|---:|---|
| `models/cox_models.json` | 27990 | `b81de5edd74a5b0226c2850cf6e03d27e89eb5cf4d60a324326a16cbcfd689ac` |
| `models/cohort_feature_distributions.json` | 79108 | `35b1eb29710d52d19a157d9fb91de1c83e259e071f8ec2d4f96fb3846e0d974a` |
| `results/modeling_results.json` | 3211 | `fe44dfff3190716800259a2774a7d1185c6d68e7aee7c54805f8f49f9faa69a4` |
| `results/external_validation.json` | 6174 | `46cdfa544486f9f266baea24afe9b132eff531f9204d1191209f5cc6f8f99378` |
| `results/volume_centered_summary.json` | 3656 | `1fbb9b1263850c795367003b905cb2fcc809c18c2185689a34fd82880b3ef74d` |

## Reconciliation

**Historical modeling results** (`results/modeling_results.json`,
generated 2026-12-21T11:08:21-08:00, about 14 minutes before the
model file): same cohort (n=422, 373 events, 49 censored), same
lambda grid {0.1, 1, 10, 100, 1000}, outer seed 42 / inner seed 123.
`cv_c_index_reference` in the model file is the fold-mean C-index from
that file rounded to 3 decimals (clinical 0.5539 -> 0.554, imaging
0.5974 -> 0.597, combined 0.6076 -> 0.608); pooled OOF values are
0.5496 / 0.5971 / 0.6064. Per-fold selected lambdas were
{1, 0.1, 0.1, 1, 0.1} for clinical and 1000 in every fold for
combined; the shipped full-cohort lambdas (10 and 1000) come from the
separate full-cohort inner CV recorded in the model file, so the
clinical lambda differing from the per-fold choices is expected, not
an inconsistency. At the recorded 4-decimal precision the clinical
inner-CV scores tie at lambda 0.1/1/10; the unrounded Phase 4B-0
record (below) shows lambda 10 is the unique maximum
(0.545340 vs 0.545317 at 0.1), consistent with a largest-lambda
tie-break. The combined lambda 1000 is at the edge of the searched
grid; no larger lambda was evaluated.

**External validation** (`results/external_validation.json`): names
`models/cox_models.json` as `locked_model_file`, applied with
"training preprocessor statistics and beta applied unchanged" to the
TCIA NSCLC Radiogenomics SEG subset (n=144, 51 deaths): clinical
C 0.660, combined C 0.637, delta -0.023 (95% CI includes 0). The
models the agent executes are therefore the same two models whose
external transport was measured; there is no separate "demo" model.

**Phase 4B-0 locked models** (`phase4b0-lock-v1`, locked
2026-12-29T17:03:48-08:00, derivation-only, held outside this
repository): the shipped file predates the lock and is a different
file, but the two shipped models are **numerically identical** to the
locked M1/M5 models. Feature order, lambda, every coefficient, and
every preprocessor statistic match exactly (max abs diff 0.0), and
the shipped cohort risk scores match the locked derivation eta values
in the same row order to within 5e-7 (6-decimal rounding). Apparent
C-indices agree at recorded precision (M1 0.5630 vs shipped 0.563;
M5 0.6306 vs shipped 0.6306).

| Locked model | SHA-256 | Lambda | Features | Relation to shipped file |
|---|---|---:|---:|---|
| M1_clinical | `a75e9c82967aec76a3634bfaa91a5d90a9f5bfe0b0acb83ad211758012a137fc` | 10 | 5 | Identical to `clinical` (coefficients + preprocessing exact) |
| M5_clinical_custom46 | `531b1536390db3f09960f0838bbdbb869325ef644485e777b5905174dabb8691` | 1000 | 51 | Identical to `clinical_plus_imaging` (coefficients + preprocessing exact) |
| M2_volume | `5084a378fa1858f8af200962b24fd4a243052895df4171f4da6c03a178f90c76` | 1 | 1 | Not shipped; not executed |
| M3_clinical_volume | `07facd269639aa15cdbca94d0a8608b82fb62785bda181ff6e5593468ce0e10b` | 10 | 6 | Not shipped; not executed |
| M7_clinical_pyradiomics107 | `456a3e86661e483a1a9f19d2a9d207165436cbeb61f6f4a595e2640917875629` | 1000 | 112 | Not shipped; not executed |

Differences that remain between the shipped file and the lock: the
lock additionally carries a Breslow baseline hazard (328 event times),
unrounded inner-CV scores, training-data and code hashes, and an
environment record; the shipped file carries none of these, plus the
cohort risk scores and CV reference values the lock does not. The
Phase 4B-1 external re-analysis C-indices for M1/M5 (0.6596 / 0.6369
in `results/volume_centered_summary.json`) therefore describe the
same coefficients the agent executes, while its M2/M3 rows describe
models the agent cannot score.

## Missing evidence and limits

- **No training or export script ships in this repository.** The
  2026-12-21 fit cannot be re-run from this repository alone. The
  exact numerical match to the independently locked Phase 4B-0 M1/M5
  models (fit from hashed training inputs under a frozen protocol)
  is the reconciliation evidence; it proves the shipped coefficients
  are the derivation-cohort fit, not that the original export path
  was itself audited.
- **No training-data hash, code hash, or environment record** is
  stored in the shipped file for the 2026-12-21 fit.
- **Cohort risk scores are unlabeled** (no patient identifiers) and
  rounded to 6 decimals; row identity rests on the Phase 4B-0 eta
  comparison above.
- **Reference distributions cover 10 of 46 imaging features**, as
  unlabeled sorted values; the other 36 features have no shipped
  cohort distribution.
- **Lambda grid edge:** combined lambda 1000 is the largest value
  searched; whether a larger lambda would have scored better in
  inner CV is unrecorded.
- Apparent C-indices (0.563 / 0.6306) are in-sample sanity values,
  not validation. Discrimination evidence is the CV and external
  results quoted above; radiomics beyond clinical + log-volume is
  not established (`results/volume_centered_summary.md`).

Research demonstration on public data. Not a medical device and not
clinical advice.
