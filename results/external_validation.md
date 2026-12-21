# External Validation of the Locked Cox Models

Date: 2026-12-21. Research demo on public TCIA data; not clinical advice.
Machine-readable results: `external_validation.json` (same directory).

## Bottom line

The locked models were applied **without any refitting** (training
preprocessor statistics and coefficients unchanged) to an independent public
NSCLC cohort: **TCIA NSCLC Radiogenomics, all 144 patients with a DICOM SEG
tumor segmentation, 51 deaths (35.4%)**.

| Model | Internal 5-fold CV C-index (training, n=422) | External C-index (n=144) | External 95% CI |
|---|---|---|---|
| Clinical only (age, T, N, M, sex) | 0.554 | **0.660** | 0.578–0.737 |
| Clinical + imaging (46 custom features) | 0.608 | **0.637** | 0.551–0.722 |
| Difference (combined − clinical) | +0.054 | **−0.023** | −0.111 to +0.072 |

So the clinical model transported *better* than its internal CV suggested,
while the internal imaging gain (+0.054) **did not replicate externally**:
adding imaging changed the C-index by −0.023 (paired bootstrap 95% CI
−0.111 to +0.072; 70% of bootstrap replicates ≤ 0). The CI includes 0, so
harm is not established — but an external benefit of the imaging features is
not demonstrated in this cohort. This is a case-mix-shift result, not a
contradiction of the internal CV: the external cohort is a much
earlier-stage surgical population with far smaller, more ground-glass
tumors (see below).

## Cohort selection

Candidates were verified through the TCIA NBIA API (series/modality counts)
and the TCIA collection pages. No data-access application or login was used
or bypassed.

| Candidate | Patients | CT + segmentation | Survival | Verdict |
|---|---|---|---|---|
| **NSCLC Radiogenomics** | 211 | **144 with SEG** | Yes (clinical CSV) | **Chosen** (CC BY 3.0) |
| NSCLC-Radiomics-Genomics (Aerts Lung3) | 89 | 0 (CT only) | Yes | Rejected: no segmentation |
| NSCLC-Radiomics-Interobserver1 | 22 | 21 | — | Rejected: too small, drawn from the training-cohort population |
| ACRIN-NSCLC-FDG-PET | 242 | 0 | — | Rejected: no segmentation |
| Anti-PD-1_Lung | 46 | 0 | — | Rejected: no segmentation |
| Lung-PET-CT-Dx | 355 | 0 | — | Rejected: no segmentation |
| 4D-Lung | 20 | 20 with RTSTRUCT | No usable endpoint identified | Rejected: too small |
| TCGA-LUAD / TCGA-LUSC / CPTAC-LSCC | 69 / 37 / 36 | 0 | — | Rejected: no segmentation |
| RADCURE (head-and-neck fallback) | 3,346 | CT + RTSTRUCT | Yes | Not used: different disease site, and imaging requires a signed TCIA Restricted License Agreement / NIH controlled access (an application) |

Aerts Lung5 is not hosted on TCIA as a downloadable collection with
segmentation; Lung3 (above) is the Aerts validation cohort available there,
and it has no segmentations.

The chosen cohort (Bakr et al., *Scientific Data* 2018; TCIA DOI
10.7937/K9/TCIA.2017.7hs46erv) is a Stanford/VA surgical NSCLC cohort with
pre-operative CT, tumor segmentation maps, and clinical data including
survival. All 144 SEG patients were used (no subsetting); all 144 extracted
successfully, with complete age/T/N/M/sex and survival data (no imputation
was needed).

## Case-mix differences (training vs external)

| Characteristic | Training: NSCLC-Radiomics (Lung1) | External: NSCLC Radiogenomics SEG subset |
|---|---|---|
| n / deaths | 422 / 373 (88.4%) | 144 / 51 (35.4%) |
| Treatment setting | Radiotherapy, mostly stage III (IIIa 112, IIIb 176) | Surgery, mostly early stage |
| Age, median | 68.6 | 69 |
| Male | 68.7% | 75.0% |
| T stage | T1 93, T2 156, T3 53, T4 117 | Tis 6, T1 68, T2 49, T3 16, T4 5 |
| N stage | N0 170, N1 23, N2 141, N3 85 | N0 115, N1 12, N2 17 |
| M1 | 5/422 (1.2%) | 4/144 (2.8%) |
| Histology | Squamous 152, large-cell 114, adeno 51, NOS 63 | Adeno 112, squamous 29, NOS 3 |
| Median survival / censoring time | 546 d overall; 476 d (dead), 3,362 d (censored) | 1,358 d overall; 600 d (dead), 1,770 d (censored) |
| Tumor volume, median (IQR) | 60.8 cm³ (24.8–125.3) | 8.1 cm³ (3.5–25.3) |
| Median in-mask HU (fo_p50), cohort median | +18 | −204 |

In short: similar age/sex, but the external tumors are roughly **7× smaller
by median volume** and far more ground-glass in appearance (median in-mask
HU −204 vs +18), in node-negative, adenocarcinoma-predominant surgical
patients. 17.5% of the combined model's input cells (1,286 / 7,344) fell
outside the training 1st/99th-percentile clip range and were clipped —
most often `glcm_contrast_mean` (60% of patients), `glcm_dissimilarity_mean`
(53%), `fo_rms` (44%), `fo_p25` (43%). The imaging feature distribution the
locked model sees externally is therefore substantially out of its training
range, which is the most plausible explanation for the vanished imaging
gain. The clinical variables, by contrast, stay in range (only 11/720 cells
clipped, mostly Tis→T1) and stage separates survival more cleanly in this
early-stage cohort, hence the higher clinical C-index.

## Methods

- **Locked model**: `models/cox_models.json` applied as-is — median-impute
  with training medians (none needed externally), clip to training
  1st/99th percentiles, standardize with training mean/SD, risk = X·β.
  No refitting, no recalibration, no feature re-selection. (Only the
  clinical and clinical+imaging models are locked in that file; the
  imaging-only model exists only as an internal CV number, so it was not
  externally validated.)
- **Features**: the same custom 46 features and formulas as the training
  extractor (`extract_features.py`: 10 shape, 24 first-order, 12 GLCM).
  The only adaptation is mask construction: DICOM SEG frames mapped to CT
  slices by `ImagePositionPatient` z (all segments unioned; segment labels
  in this collection are generic, e.g. "Heart"/"Tissue"/"Segmentation").
  Alignment was sanity-checked: in-mask HU medians are tumor-like, whereas
  flipped masks give lung-air values (~−850 HU).
- **Download**: SEG series plus tumor-bearing CT slices ±1 slice via the
  NBIA API (4,334 slices, ~3.4 GB total on disk) instead of full thin-slice
  series (~21 GB for the referenced CTs). Feature equivalence against
  full-series extraction was verified exactly (max abs difference 0.0) on
  the first 3 patients, which were downloaded in full. Note 49/144 SEG
  objects reference a z-cropped CT series containing only tumor slices;
  in-plane dimensions remain 512×512 and masks do not touch the in-plane
  edges.
- **Clinical mapping**: age at histological diagnosis; pathological T
  (Tis=0, T1a/b=1, T2a/b=2, T3=3, T4=4), N0–N2, M binary (M1a/b=1),
  `gender_male`. Training used clinical (not pathological) stage — a
  further, unavoidable mismatch.
- **Survival endpoint**: primary origin = surgery (dead: provided
  "Time to Death (days)"; alive: last-known-alive minus CT date plus
  CT-to-surgery interval). Sensitivity analysis with CT-date origin from
  the shifted dates changes both C-indices by ≤0.003 (clinical 0.660,
  combined 0.640).
- **Metric**: Harrell's C-index with the same tie convention as the
  training code (5,155 comparable pairs); 95% CIs from 2,000 patient-level
  bootstrap replicates; the delta CI is a paired bootstrap.

## Limitations

- 51 events: CIs are wide (±~0.08), and the delta CI cannot rule out a
  small imaging benefit or harm.
- Single external cohort, and an extreme case-mix shift (surgical,
  early-stage, ground-glass adenocarcinoma vs advanced RT cohort). A
  stage-matched RT cohort would be a fairer transport test but none with
  public segmentation + survival was found without an application
  (RADCURE is head-and-neck and restricted-access).
- Pathological vs clinical staging, different segmentation protocol
  (SEG vs RTSTRUCT GTV), thin-slice diagnostic CT vs planning CT, and
  custom (non-PyRadiomics) features all add transport friction that this
  analysis cannot separate.
- Discrimination only; no calibration assessment (the locked model stores
  no baseline hazard, so absolute-risk calibration is not possible from
  the model file as-is).

## Files

- This summary and `external_validation.json`: repo `results/`.
- Working data, scripts, features, and per-patient risk scores:
  the external-validation working directory
  (`data/clinical_raw.csv`, `data/dicom/`, `scripts/download_slices.py`,
  `scripts/extract_features_seg.py`, `scripts/score_external.py`,
  `output/features.csv`, `output/external_scored.csv`,
  `output/slice_download_plan.csv`).

---

## v2 (2026-12-21): shift diagnosis and prespecified domain adaptation

The locked-model result above stands as the external-validation finding.
This section is a separate, clearly labeled adaptation analysis: can
prespecified domain-adaptation strategies recover an imaging benefit on
the external cohort without leaking test outcomes? All strategies below
were specified before running and all are reported. Machine-readable
results: `external_validation_adaptation.json`; script:
`external-validation/scripts/adaptation_v2.py` (working directory).

### Shift diagnosis

The shift is extreme and almost entirely in the imaging block:

- A ridge-logistic domain classifier on the 46 imaging features separates
  the two cohorts with 5-fold CV **AUC 0.986** — the cohorts are nearly
  perfectly distinguishable from imaging features alone.
- Median population stability index (PSI, internal decile bins) is
  **1.48 for imaging features** vs 0.13 for clinical features; 42/46
  imaging features have PSI > 0.25 (the usual "major shift" threshold)
  and all 46 exceed 0.1. Largest: `fo_uniformity` (PSI 3.95),
  `fo_p25` (3.84; median −24.5 HU internal vs −583 HU external),
  `fo_entropy` (3.64), `fo_frac_soft` (3.60), `fo_p10` (3.55),
  `fo_rms` (3.51). Tumor volume median 60.8 vs 8.1 cm³ (PSI 1.48);
  in-mask median HU +18 vs −204.
- Clinical shift is concentrated in stage (N stage PSI 2.10, T stage
  0.77); age/sex/M are essentially unshifted. Stage stays in range, so
  the clinical model extrapolates mildly; imaging inputs extrapolate
  massively (17.5% of combined-model cells clipped at training 1/99
  percentiles, up to 60% for `glcm_contrast_mean`).

### Adaptation strategies: external C-index

Baseline: locked clinical-only **0.660**. CV strategies are repeated
nested CV (adaptation estimated in external training folds only; lambda
by inner CV); the primary estimate is the repeat-mean C-index, and delta
CIs are paired patient bootstrap (2,000) on the reported scores,
conditional on OOF predictions for CV strategies.

| Strategy | External C-index | Delta vs locked clinical (95% CI) |
|---|---|---|
| Locked clinical (baseline) | 0.660 | — |
| Locked clinical+imaging (v1) | 0.637 | −0.023 (−0.116 to +0.073) |
| B. Quantile harmonization → locked | 0.627 ± 0.003 (20 repeats) | −0.032 (−0.126 to +0.061) |
| B2. Quantile, full-cohort transductive (sensitivity) | 0.628 | −0.031 (−0.124 to +0.063) |
| C1. Winsorize imaging 5/95 → locked | 0.627 | −0.033 (−0.127 to +0.064) |
| C2. Winsorize imaging 10/90 → locked | 0.631 | −0.028 (−0.117 to +0.066) |
| D1. Refit imaging, locked clinical offset | 0.648 ± 0.028 | −0.008 (−0.060 to +0.042) |
| D2. Prior-centered refit (toward locked imaging β) | 0.655 ± 0.018 | +0.000 (−0.071 to +0.074) |
| D3. Refit clinical only (diagnostic) | 0.671 ± 0.009 | +0.025 (−0.030 to +0.088) |
| D3. Refit imaging only (diagnostic) | 0.580 ± 0.030 | −0.062 (−0.159 to +0.028) |
| D3. Refit combined (diagnostic) | 0.621 ± 0.021 | −0.016 (−0.090 to +0.054) |
| E1. Pooled training + cohort indicator | 0.620 ± 0.018 (external subset) | −0.033 (−0.120 to +0.055) |
| E2. Pooled training, no indicator | 0.599 ± 0.021 (external subset) | −0.052 (−0.149 to +0.039) |

Leave-one-cohort-out, reverse direction (train external, test internal):
clinical 0.564, combined 0.561 — imaging does not help in that direction
either. Pooled-CV internal-subset C-index was 0.596 (with indicator) /
0.599 (without), below the internal-only CV 0.608, so pooling hurt both
cohorts relative to cohort-specific modeling.

**No adaptation strategy beats locked clinical-only externally.** The
closest is D2 (prior-centered transfer refit), which essentially ties the
baseline (0.655 vs 0.660, delta CI spanning 0). Unsupervised
harmonization (B) and tighter winsorizing (C) make things slightly
worse: forcing early-stage ground-glass tumors into the advanced-cohort
feature distribution destroys what little ranking signal the locked
imaging score had. The diagnostic refits show why: imaging features
refit *within* the external cohort reach only 0.580 CV, while clinical
variables refit externally reach 0.671 — in this early-stage surgical
population, stage/age carry the prognostic signal and these 46 features
add little on top, however they are adapted. With 51 events all delta
CIs are wide, so a small benefit cannot be excluded; it is simply not
demonstrated by any prespecified strategy.

### A. Recalibration: calibration fixed, discrimination unchanged

Recalibration (slope + baseline hazard from external training folds)
cannot change the C-index under a positive slope, and it did not
(OOF 0.630 vs locked 0.637; the small difference is fold-specific slopes
re-ranking across folds). What it fixes is absolute risk, which was
badly miscalibrated under transport:

| Combined model | Locked (internal baseline) | Recalibrated (OOF) |
|---|---|---|
| Calibration slope | 1.86 | 0.96 |
| Mean predicted 2-y event prob (observed KM 0.205) | 0.551 | 0.203 |
| Mean predicted 5-y event prob (observed KM 0.381) | 0.763 | 0.381 |
| IPCW Brier, 2 y / 5 y | 0.299 / 0.554 | 0.171 / 0.337 |

The locked model overpredicts external mortality ~2.7× at 2 years
because the training cohort's baseline hazard (88% deaths) does not
transport to a surgical cohort (35% deaths), and ridge shrinkage left
the risk spread too narrow (slope 1.86). Recalibration on a modest
external sample repairs calibration-in-the-large and slope. Note the
recalibrated *clinical* model still has lower Brier than recalibrated
combined (2 y: 0.157 vs 0.171; 5 y: 0.312 vs 0.337), consistent with
the discrimination result.

### v2 conclusion

Domain adaptation does not rescue the imaging gain in this cohort.
Calibration is repairable by recalibration; discrimination is not,
because the limiting factor is not feature scaling but case-mix: the
imaging signal itself is weak in early-stage surgical patients with
small ground-glass tumors. The honest transportability claim remains:
imaging-enhanced prognostic scores validated in an advanced RT cohort
should not be assumed to add value in early-stage surgical populations
without cohort-specific validation, and absolute risks must be
recalibrated before any use in a new population.
