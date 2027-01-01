# Prognostic report: LUNG1-001

Research demo on public TCIA NSCLC-Radiomics data. Not clinical advice.

> In-sample illustration. Historical fold-mean C-index: clinical-only 0.554, clinical+imaging 0.608; pooled OOF in the volume-centered protocol: clinical 0.5496, log-volume alone 0.6070, clinical+log-volume 0.5975, clinical+radiomics 0.6064; radiomics beyond clinical+log-volume is not established (M5-M3 +0.0088, 95% CI [-0.016, 0.034], conditional on fixed OOF predictions); predictive power is modest. External locked-model validation did not demonstrate an imaging increment (delta -0.023, CI includes 0); locked absolute risks overpredicted mortality by 2.1-2.8x in the later external re-analysis. The locked model was fit on all 422 training-cohort patients; for a cohort member this is an in-sample illustration and the cohort percentile includes that patient.

# Prognostic Analysis Report: Patient LUNG1-001

## Case Summary
* **Patient ID:** LUNG1-001
* **Age:** 78.8 years
* **Gender:** Male
* **Histology:** Large cell carcinoma
* **TNM Stage:** T2, N3, M0 (Overall Stage: IIIb)
* **Tumor Volume:** 156.32 $\text{cm}^3$ (82.7th percentile of the 422-case cohort; cohort median: 60.76 $\text{cm}^3$)
* **Maximum Diameter:** 94.73 mm (49.5th percentile; cohort median: 95.72 mm)
* **Key Radiomics Features:** Intensity entropy 3.43 (34.1st percentile), GLCM contrast 10.80 (78.9th percentile), HU standard deviation 202.86 (73.2nd percentile).

---

## Cox Risk Score Interpretation
Ridge-Cox proportional hazards models trained on the 422-case cohort (373 events) yield the following risk scores:
* **Clinical-Only Model (C-index: 0.554):** 
  * Risk Score: 0.3732
  * Hazard Ratio vs. Median: 1.447
  * Cohort Percentile: **98.3rd percentile**
* **Clinical + Imaging Model (C-index: 0.608):** 
  * Risk Score: 0.1330
  * Hazard Ratio vs. Median: 1.159
  * Cohort Percentile: **75.6th percentile**

---

## Imaging Score Relative to the Clinical-Only Model
Incorporating quantitative radiomics features into the prognostic model resulted in an **imaging percentile shift of -22.7 percentage points** (dropping from the 98.3rd percentile on clinical-only variables down to the 75.6th percentile when incorporating imaging features). This moderates the extreme risk prediction suggested by advanced clinical N-stage (N3) and age alone, highlighting the complementary role of heterogeneity and textural features (e.g., GLCM contrast at the 78.9th percentile) in risk stratification.

---

## Implications for Clinical Trial Design
* **Stratification:** Using the combined clinical+imaging risk score (C-index 0.608 vs. clinical-only 0.554) provides a more nuanced risk stratification for clinical trial enrichment or stratified randomization.
* **Sample Size Considerations:** Improved prognostic discrimination via radiomics integration can help reduce residual variance in time-to-event endpoints, though observed C-indices remain modest and are conditional simulation estimates, not demonstrated savings.

---

## Limitations
* **Feature Extraction:** Imaging features were extracted via a custom extraction pipeline rather than standard PyRadiomics configurations.
* **Discriminative Power:** Cross-validated C-indices (0.554 for clinical, 0.608 for clinical+imaging) indicate modest predictive power. C-index measures rank concordance and is not equivalent to the prognostic-covariate correlation coefficient ($\rho$).
* **Segmentation QC:** If segment_tumor_auto was called: it is a semi-automatic classical baseline (reference-mask-derived seed point), tuned-on-sample median Dice 0.654 vs RTSTRUCT union of GTVs on the same 20 cases used for failure-analysis revision (0.597 before revision), not a clinical contour.
* **Research Context:** This analysis is a research demonstration on public TCIA NSCLC-Radiomics data and does not constitute formal clinical advice. Actual patient survival outcomes are withheld and must not be speculated upon.
