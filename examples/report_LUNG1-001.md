# Prognostic report: LUNG1-001

Research demo on public TCIA NSCLC-Radiomics data. Not clinical advice.

# Prognostic Analysis Report: Patient LUNG1-001

## Case Summary
* **Patient ID:** LUNG1-001
* **Age / Gender:** 78.75 years / Male
* **Histology:** Large cell carcinoma
* **Stage:** T2, N3, M0 (Overall Stage IIIb)
* **Tumor Volume:** 156.32 cm³ (82.7th percentile of the 422-case cohort)
* **Maximum Diameter:** 94.73 mm (49.5th percentile)

---

## Cox Risk Score Interpretation
Ridge-Cox proportional hazards models trained on the 422-case public NSCLC-Radiomics cohort yield the following risk stratifications:
* **Clinical-Only Model:** Risk score = 0.3732 (Hazard Ratio vs. cohort median = 1.447; **98.3rd percentile** of the cohort).
* **Clinical + Imaging Model:** Risk score = 0.1330 (Hazard Ratio vs. cohort median = 1.159; **75.6th percentile** of the cohort).

---

## What Imaging Adds Over the Clinical-Only Model
Incorporating quantitative radiomics features shifts the patient's relative cohort risk percentile downward by **22.7 percentage points** (from the 98.3rd percentile on clinical features alone down to the 75.6th percentile when combining clinical and imaging features). 

Key imaging characteristics include:
* **Intensity Entropy:** 3.43 (34.1st percentile; cohort median 3.78)
* **HU Standard Deviation:** 202.86 (73.2nd percentile; cohort median 158.35)
* **GLCM Contrast:** 10.80 (78.9th percentile; cohort median 7.58)
* **Tumor Volume:** 156.32 cm³ (82.7th percentile; cohort median 60.76 cm³)

While the patient presents with advanced N3 nodal stage and large tumor volume, specific texture and heterogeneity metrics (such as moderate intensity entropy) temper the excessively pessimistic risk estimate produced by the clinical-only model.

---

## Implications for Clinical Trial Design
* **Stratification:** Multi-modal risk scores (clinical + imaging) capture complementary tumor phenotype information beyond standard TNM staging and demographics.
* **Cohort Enrichment:** Combining quantitative CT radiomics with clinical variables helps refine risk stratification in heterogeneous NSCLC populations, potentially improving statistical power and efficiency in clinical trial design.

---

## Limitations
* Imaging features are derived from a custom extraction pipeline rather than standard PyRadiomics configurations.
* Cross-validated C-index values (clinical-only: 0.554; clinical + imaging: 0.608) indicate modest predictive discrimination.
* The C-index represents rank-order concordance and should not be conflated with direct prognostic-covariate correlation ($\rho$).
* This report is a research demonstration using public TCIA data and does not constitute formal clinical advice. Actual patient survival outcomes are withheld and must not be speculated upon.
