# Prognostic report: LUNG1-091

Research demo on public TCIA NSCLC-Radiomics data. Not clinical advice.

# Prognostic Imaging Analysis Report: Patient LUNG1-091

## Case Summary
- **Patient ID:** LUNG1-091
- **Demographics & Clinical Stage:** Male, age 76.4; Histology: nos; T-stage: 3, N-stage: 2, M-stage: 0, Overall Stage: IIIa.
- **Imaging & Segmentation (DICOM):** 135 CT slices present; 154,056 mask voxels across 3 ROI structures (`GTV-1`, `gtv-2`, `gtv-3`).
- **Key Quantitative Imaging Features (vs. 422-case cohort median):**
  - **Tumor Volume:** 441.15 cm³ (98.6th percentile; cohort median 60.76 cm³)
  - **Max Diameter:** 139.71 mm (81.3th percentile; cohort median 95.72 mm)
  - **Intensity Mean (HU):** 70.27 (99.1st percentile; cohort median -25.69)
  - **Intensity Entropy:** 2.39 (3.8th percentile; cohort median 3.78)
  - **GLCM Homogeneity:** 0.71 (70.9th percentile; cohort median 0.66)

---

## Cox Risk Score Interpretation
Ridge-Cox proportional hazards models trained on the 422-case NSCLC-Radiomics cohort yield the following risk scores for Patient LUNG1-091:
- **Clinical-Only Model:** Risk score = 0.2683 (Hazard Ratio vs. cohort median = 1.302; 90th cohort percentile).
- **Clinical + Imaging Model:** Risk score = 0.8318 (Hazard Ratio vs. cohort median = 2.330; 100th cohort percentile).

---

## What Imaging Adds Over the Clinical-Only Model
Incorporating quantitative radiomics features shifts the patient's estimated risk percentile upward by 10 percentage points (from the 90th to the 100th percentile of the cohort). The integrated clinical-plus-imaging model demonstrates an improved cross-validated C-index (0.608) compared to the clinical-only baseline (0.554), capturing substantial risk stratification value from volumetric and textural tumor characteristics (such as the large 441.15 cm³ volume and high mean attenuation).

---

## Implications for Clinical Trial Design
Integrating baseline quantitative CT radiomics with standard clinical staging (TNM) allows for more refined risk stratification in non-small cell lung cancer cohorts. By stratifying patients more accurately into high- and low-risk subgroups, clinical trials can potentially optimize statistical power, balance baseline prognosis across treatment arms, or adaptively stratify high-risk patient accrual (e.g., cases with elevated hazard ratios exceeding 2.3x the cohort median).

---

## Limitations
1. Imaging features were extracted using a custom pipeline rather than standardized PyRadiomics implementations.
2. The cross-validated C-index for the clinical+imaging model is modest (0.608 vs 0.554 for clinical-only), indicating limited individual discriminative capacity.
3. The C-index reflects rank-order concordance and should not be conflated with direct prognostic-covariate correlation ($\rho$).
4. This analysis is an exploratory research demo on public TCIA data and does not constitute formal medical advice or clinical guidance. Actual survival outcomes are withheld and must not be speculated upon.
