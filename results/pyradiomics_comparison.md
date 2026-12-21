# PyRadiomics standard re-extraction vs custom features (NSCLC-Radiomics, n = 422)

Generated 2026-12-21. Machine-readable results: `pyradiomics_comparison.json`
(this folder; identical copy at
`nsclc-radiomics/output/pyradiomics_modeling_results.json`).
Feature table: `nsclc-radiomics/output/pyradiomics_features.csv`
(422 patients × 110 columns, of which 107 are `original_*` PyRadiomics features).

## Bottom line

PyRadiomics standard features perform **essentially the same** as the 46 custom
features under the identical Cox protocol. Imaging-only improves by +0.005
C-index on fold average (0.603 vs 0.597) with inconsistent sign across folds;
clinical+imaging is unchanged (0.608 vs 0.608). The custom-feature results are
not an artifact of the non-standard extraction, and switching to the standard
feature set does not materially change the prognostic signal in this cohort.

| Model | Custom features (46) | PyRadiomics (107) | Paired fold difference (PyRadiomics − custom) |
|---|---|---|---|
| Clinical only (5, unchanged) | 0.554 ± 0.027 (pooled OOF 0.550) | — | — |
| Imaging only | 0.597 ± 0.031 (pooled 0.597) | **0.603 ± 0.018 (pooled 0.598)** | +0.005 ± 0.025 |
| Clinical + imaging | 0.608 ± 0.029 (pooled 0.606) | **0.608 ± 0.016 (pooled 0.605)** | +0.000 ± 0.019 |

Per-fold C-indices — imaging: PyRadiomics [0.612, 0.580, 0.627, 0.601, 0.594]
vs custom [0.616, 0.550, 0.610, 0.584, 0.627]; clinical+imaging: PyRadiomics
[0.619, 0.587, 0.629, 0.600, 0.605] vs custom [0.618, 0.564, 0.626, 0.595, 0.635].
Fold-to-fold sd is smaller with PyRadiomics, but with only 5 folds that is
descriptive, not evidence of greater stability. The clinical+imaging gain over
clinical-only is +0.054 for both feature sets.

## How PyRadiomics was installed (previously blocked on Python 3.12)

- System Python is 3.12.3 only; PyRadiomics' versioneer build fails there
  (`configparser.SafeConfigParser` was removed in Python 3.12). System pip is
  externally managed (PEP 668), so `uv` was installed into a throwaway venv,
  then `uv python install 3.11` (CPython 3.11.18) and a dedicated venv was
  created at a Python 3.11 virtual environment.
- `pyradiomics==3.1.0` (latest) could not be built from its PyPI sdist on
  Python 3.11: the sdist is missing the C headers
  (`radiomics/src/_cmatrices.c:6:10: fatal error: cmatrices.h: No such file or
  directory`). A GitHub clone attempt stalled and was abandoned once a working
  route was found.
- The `pyradiomics==3.0.1` sdist does include the headers and built successfully
  on Python 3.11 after pre-installing `numpy<2`, `setuptools`, `wheel`, and
  `versioneer` and installing with `--no-build-isolation` (the package does not
  declare its build dependencies, so isolated builds fail with
  `ModuleNotFoundError: No module named 'numpy'` / `'versioneer'`).
  Verified: `import radiomics` → `v3.0.1`.
- Final environment: Python 3.11.18, PyRadiomics 3.0.1, SimpleITK 2.6.0,
  numpy 2.4.6, pandas 3.1.2, pydicom 3.0.2, scikit-image 0.26.0, scipy 1.17.1.

## Extraction settings (fixed before extraction)

Script: `nsclc-radiomics/scripts/extract_pyradiomics.py` (settings documented in
its docstring; checkpointed, resumable).

- **Mask**: identical to the custom extraction — union of all GTV/tumor ROIs in
  the RTSTRUCT, contours rasterized per slice by ReferencedSOPInstanceUID,
  tolerant of contours referencing missing slices. Validation: mask voxel counts
  match the custom extraction for **all 422 patients**; PyRadiomics
  `original_shape_VoxelVolume` correlates 1.000 with the custom volume
  (median relative difference 0.7%, from 1 mm resampling) and
  `original_firstorder_Mean` correlates 0.998 with the custom mean HU.
- **Image**: CT DICOM series read with SimpleITK (GDCM); array ordering verified
  voxel-identical to the custom IPP-sorted volume on sampled patients. Slice
  spacing set to the median IPP z-difference (nominal spacing, as in the custom
  extraction) rather than SimpleITK's mean spacing, which missing slices
  inflate (e.g. LUNG1-014/021/085). One patient (LUNG1-246) has direction
  diag(1, 1, −1); its mask array was z-flipped to match SimpleITK's slice order
  (verified voxel-identical to the z-flipped custom volume).
- **PyRadiomics settings**: Original image type only (no Wavelet/LoG filtered
  images); all feature classes enabled (shape 14, firstorder 18, GLCM 24,
  GLRLM 16, GLSZM 16, GLDM 14, NGTDM 5 = **107 features**); `binWidth = 25` HU
  (fixed-bin-width discretization, the CT standard); no intensity normalization
  (HU are absolute); isotropic resampling to **1 × 1 × 1 mm** with
  `sitkBSpline` interpolation (native spacing is ~0.8–1.0 mm in-plane but
  ~3 mm through-plane); `correctMask = True`, `force2D = False`, label 1,
  `voxelArrayShift = 0`, default `padDistance`; `additionalInfo = False`
  (diagnostics only; does not affect feature values).
- Result: 422/422 patients extracted, 0 failures after the LUNG1-246 direction
  fix, no NaN or infinite feature values, no constant features.

## Modeling protocol (identical to the custom-feature run)

Script: `nsclc-radiomics/scripts/model_pyradiomics.py`, which imports the
evaluation code from `scripts/model_survival.py` rather than re-implementing it.
Ridge-penalized Cox (Breslow ties); outer 5-fold CV stratified on event status
(seed 42); lambda selected inside each training fold by inner 5-fold CV
(seed 123) over {0.1, 1, 10, 100, 1000} by pooled inner out-of-fold C-index;
preprocessing fit on training folds only (median impute → 1%/99% clip →
standardize); same clinical block (age, T, N, M binary, gender); rows reordered
to the custom run's exact PatientID sequence so CV folds are identical —
verified by re-running the clinical-only model through this pipeline and
reproducing its fold C-indices exactly ([0.5645, 0.5313, 0.5222, 0.5615,
0.5899], mean 0.5539).

Lambda = 1000 (grid maximum) was selected in every fold for both PyRadiomics
imaging models, as it was for the custom imaging models. A supplementary
sensitivity run with the grid extended to {…, 10000, 100000} gave slightly
*lower* C-indices (imaging 0.596, clinical+imaging 0.603; lambda 10000 chosen
in 2 of 5 folds), so the headline comparison is not hiding a PyRadiomics
advantage behind the lambda grid. Details in the JSON under
`sensitivity_extended_lambda_grid`.

## Interpretation and caveats

- The near-identical C-indices mean the earlier custom-feature findings
  (imaging ≈ 0.60, clinical+imaging ≈ 0.61, +0.054 over clinical) are robust to
  the feature-extraction implementation. For external comparability and
  publication-style reporting, the PyRadiomics feature set is the one to cite;
  for predictive performance in this cohort, the choice does not matter.
- 107 features with n = 422 (373 events) is a high-dimensional ridge problem;
  the model relies heavily on shrinkage (lambda at the grid maximum). No feature
  selection was applied, matching the custom-feature protocol; a
  selection-based pipeline could rank the two feature sets differently.
- Original-image features only: filtered-image (Wavelet/LoG) PyRadiomics
  features (~1,400 total) were out of scope for this comparison and remain
  untested here.
- Single-cohort internal CV only; C-index differences of ±0.005 are well within
  fold noise (paired sd 0.019–0.025). External validation is a separate step.
- PyRadiomics 3.0.1 (2020) was used because the 3.1.0 sdist does not build;
  feature definitions follow the IBSI standard implemented in 3.0.1.

## Reproduction

```bash
cd <nsclc-radiomics-data-dir>
./venv-pyradiomics/bin/python scripts/extract_pyradiomics.py --workers 3
./venv-pyradiomics/bin/python scripts/model_pyradiomics.py
```
