# Prognostic report: LUNG1-091

Research demo on public TCIA NSCLC-Radiomics data. Not clinical advice.

> In-sample illustration. Historical fold-mean C-index: clinical-only 0.554, clinical+imaging 0.608; pooled OOF in the volume-centered protocol: clinical 0.5496, log-volume alone 0.6070, clinical+log-volume 0.5975, clinical+radiomics 0.6064; radiomics beyond clinical+log-volume is not established (M5-M3 +0.0088, 95% CI [-0.016, 0.034], conditional on fixed OOF predictions); predictive power is modest. External locked-model validation did not demonstrate an imaging increment (delta -0.023, CI includes 0); locked absolute risks overpredicted mortality by 2.1-2.8x in the later external re-analysis. The locked model was fit on all 422 training-cohort patients; for a cohort member this is an in-sample illustration and the cohort percentile includes that patient.

# Prognostic Analysis Report: Patient LUNG1-091

## Case Summary
* **Patient ID:** LUNG1-091
* **Age / Gender:** 76.4 years, Male
* **Histology:** NSCLC (not otherwise specified, NOS)
* **Stage:** T3 N2 M0, Overall Stage IIIa
* **Imaging Characteristics (Extracted Features & Cohort Percentiles vs. $N=422$ NSCLC-Radiomics Cohort):**
  * **Tumor Volume:** $441.15\text{ cm}^3$ (98.6th percentile; cohort median $60.76\text{ cm}^3$)
  * **Maximum 3D Diameter:** $139.71\text{ mm}$ (81.3rd percentile; cohort median $95.72\text{ mm}$)
  * **Mean HU:** $70.27$ (99.1st percentile; cohort median $-25.69$)
  * **Intensity Entropy:** $2.39$ (3.8th percentile; cohort median $3.78$)
  * **HU Standard Deviation:** $64.30$ (4.5th percentile; cohort median $158.35$)
  * **GLCM Contrast:** $2.96$ (5th percentile; cohort median $7.58$)
  * **GLCM Homogeneity:** $0.71$ (70.9th percentile; cohort median $0.66$)

---

## Cox Risk Score Interpretation
Ridge-Cox proportional hazards models trained on the 422-case public TCIA cohort yield the following risk stratifications:
* **Clinical-Only Model:** Risk score = $0.2683$, hazard ratio vs. cohort median = $1.30$, cohort percentile = $90$th. (Cross-validated Harrell’s C-index = $0.554$).
* **Clinical + Imaging Model:** Risk score = $0.8318$, hazard ratio vs. cohort median = $2.33$, cohort percentile = $100$th. (Cross-validated Harrell’s C-index = $0.608$).

---

## Imaging Score Relative to the Clinical-Only Model
* **Model Discrimination:** Historical fold-mean Harrell's C-index was $0.554$ (clinical-only) and $0.608$ (clinical + imaging); later volume-centered analysis does not establish radiomics beyond clinical + log-volume.
* **Percentile Shift:** The patient's risk ranking shifts upward by $10$ percentiles (from the 90th to the 100th percentile) upon integrating spatial, volumetric, and textural imaging features.

---

## Implications for Clinical Trial Design
* **Stratification:** High clinical+imaging scores could support stratified randomization, subject to transport validation.
* **Statistical Efficiency:** Integrating quantitative imaging covariates into risk-stratified trial designs can help account for baseline prognostic heterogeneity. Note that C-index values do not equal direct correlation coefficients ($\rho$), and sample-size figures are conditional simulation estimates under specific assumptions, not demonstrated savings.

---

## Limitations
* **Feature Extraction:** Imaging features are derived from a custom extraction pipeline and are not strict PyRadiomics-standard implementations.
* **Discriminative Power:** The cross-validated C-index for the clinical+imaging model is modest ($0.608$).
* **Segmentation QC:** If segment_tumor_auto was called: it is a semi-automatic classical baseline (reference-mask-derived seed point), tuned-on-sample median Dice 0.654 vs RTSTRUCT union of GTVs on the same 20 cases used for failure-analysis revision (0.597 before revision), not a clinical contour.
* **Scope:** This analysis is a research demonstration on public TCIA data and does not constitute clinical advice. Survival outcome data for this patient are withheld from this agent, and no speculation is made regarding actual patient survival.
