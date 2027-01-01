# Data

This repository redistributes no source images, masks or contours,
DICOM/NIfTI files, or clinical tables. It does ship numeric
derivatives keyed by the source datasets' public pseudo-identifiers
(per-case metrics, per-patient predictions, cohort model artifacts);
see [`../NOTICE.md`](../NOTICE.md) for the license covering each
derived file. Download the public
**NSCLC-Radiomics** collection from TCIA
(https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI, CC BY-NC 3.0):
422 patients, CT + RTSTRUCT series, plus the clinical/survival table
(`Lung1.clinical.csv`).

Expected local layout (pass the root with `--data-root` or
`$ONCOLOGY_DATA_ROOT`):

```
<data-root>/
  data/Lung1.clinical.csv
  data/dicom/<SeriesInstanceUID>/*.dcm     # CT and RTSTRUCT series
  output/series_list.csv                   # TCIA series listing with
                                           # PatientID, Modality,
                                           # SeriesInstanceUID, ImageCount
```

Flat variants (`<data-root>/Lung1.clinical.csv`, `<data-root>/dicom/`,
`<data-root>/series_list.csv`) are also accepted. The SEG series are not
needed; tumor masks are rasterized from RTSTRUCT contours.

Survival columns (`Survival.time`, `deadstatus.event`) are used only for
offline model training and post-hoc sanity checks. The agent tools never
return them to the model.

## Other collections used by the evaluation scripts

- **Medical Segmentation Decathlon Task01_BrainTumour** (BraTS
  2016/2017 subset, CC BY-SA 4.0, http://medicaldecathlon.com/):
  `scripts/evaluate_brats_segmentation.py` fetches the 40 sampled
  cases by HTTP Range from the public MSD archive into the
  git-ignored `data/msd_task01/` cache. Per-case metrics derived
  from it are shared under CC BY-SA 4.0; see `../NOTICE.md`.
- **TCIA Soft-tissue-Sarcoma** (CC BY 3.0,
  https://doi.org/10.7937/K9/TCIA.2015.7GO2GSKS):
  `scripts/evaluate_sarcoma_cross_cancer.py` downloads MR,
  RTSTRUCT, and the clinical spreadsheet into the git-ignored
  `data/soft_tissue_sarcoma/` cache. Per-patient predictions and
  extraction metadata derived from it are attributed in
  `../NOTICE.md`.
- **TCIA NSCLC Radiogenomics** (CC BY 3.0,
  https://doi.org/10.7937/K9/TCIA.2017.7hs46erv): external-validation
  cohort; only aggregate results are shipped, attributed in
  `../NOTICE.md`.
