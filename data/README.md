# Data

This repository contains no patient data. Download the public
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
