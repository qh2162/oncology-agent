# Prognostic report: LUNG1-091

Research demo on public TCIA NSCLC-Radiomics data. Not clinical advice.

> In-sample illustration: this patient is in the 422-patient training cohort; the locked model was fit on all 422 including this patient, and cohort percentiles include this patient. Historical fold-mean C-indices are clinical 0.554 and clinical+imaging 0.608. Later pooled OOF values are clinical 0.5496, log-volume alone 0.6070, clinical+log-volume 0.5975, clinical+radiomics 0.6064; radiomics beyond clinical+log-volume is not established (M5-M3 +0.0088, 95% CI [-0.016, 0.034]). External locked-model imaging delta was -0.023 (CI includes 0), with 2.1-2.8x mortality overprediction in the later re-analysis.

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

Patient LUNG1-091 exhibits an elevated baseline clinical-only risk profile. When incorporating quantitative imaging features (notably substantial tumor volume and high mean attenuation), the combined risk score places the patient at the top of the cohort distribution (100th percentile), reflecting an estimated hazard ratio of $2.33$ relative to the cohort median.

---

## Imaging Score Relative to the Clinical-Only Model
* **Model Discrimination:** Historical fold-mean Harrell's C-index was $0.554$ (clinical-only) and $0.608$ (clinical + imaging); later volume-centered analysis does not establish radiomics beyond clinical + log-volume.
* **Percentile Shift:** The patient's risk ranking shifts upward by $10$ percentiles (from the 90th to the 100th percentile) upon integrating spatial, volumetric, and textural imaging features. This captures high-risk morphological features—such as exceptionally large tumor volume ($441.15\text{ cm}^3$)—that standard TNM staging and clinical descriptors do not fully quantify.

---

## Implications for Clinical Trial Design
* **Stratification:** Patients with high clinical+imaging risk scores (such as LUNG1-091 at the 100th cohort percentile with a hazard ratio of $2.33$) represent a high-risk subgroup that may benefit from stratified randomization in clinical trials evaluating treatment intensification or novel systemic therapies.
* **Statistical Efficiency:** Integrating quantitative imaging covariates into risk-stratified trial designs can help account for baseline prognostic heterogeneity. Note that C-index values do not equal direct correlation coefficients ($\rho$), and sample-size figures are conditional simulation estimates under specific assumptions, not demonstrated savings.

---

## Limitations
* **Feature Extraction:** Imaging features are derived from a custom extraction pipeline and are not strict PyRadiomics-standard implementations.
* **Discriminative Power:** The cross-validated C-index for the clinical+imaging model is modest ($0.608$). Prognostic models of this type explain a portion of cohort-level variance but cannot deterministically predict individual outcomes.
* **Segmentation Quality:** Automatic tumor segmentation was performed using a classical seeded geodesic baseline (single seed point), achieving a tuned-on-sample median Dice coefficient of $0.654$ on the same 20 cases used for failure-analysis revision (0.597 before revision; reference-mask-derived seed; union of GTVs); this serves as an automated surrogate and does not replace expert manual clinical contours.
* **Scope:** This analysis is a research demonstration on public TCIA data and does not constitute clinical advice. Survival outcome data for this patient are withheld from this agent, and no speculation is made regarding actual patient survival.
