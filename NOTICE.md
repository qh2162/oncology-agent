# Data licenses and attribution

The software code in this repository is licensed under the MIT License
(see [`LICENSE`](LICENSE)). That license does not relicense the source
datasets below, and it does not cover the data-derived result files
designated in this notice. Those files remain subject to the terms of
the dataset they were derived from, as noted per collection.

No source images, segmentation masks or contours, DICOM or NIfTI files,
or clinical tables are redistributed in this repository. What is
shipped includes numeric derivatives keyed by the source datasets' own
public pseudo-identifiers: per-case segmentation metrics, per-patient
model predictions and extraction metadata, cohort-level model
coefficients and distributions, and example model outputs for two
public-cohort cases. Each collection, its license, the derived files,
and the changes made are listed below. Nothing here suggests that any
dataset creator or archive endorses this repository or its results.

## Medical Segmentation Decathlon, Task01_BrainTumour (CC BY-SA 4.0)

The brain MRI segmentation check uses the Medical Segmentation
Decathlon (MSD) Task01_BrainTumour release, a subset of the BraTS 2016
and 2017 challenge data, obtained from the public MSD distribution
(http://medicaldecathlon.com/). The MSD data are licensed under the
Creative Commons Attribution-ShareAlike 4.0 International License
(CC BY-SA 4.0): https://creativecommons.org/licenses/by-sa/4.0/

The following derived files are shared under CC BY-SA 4.0, not under
the MIT License:

- `results/brats_segmentation_evaluation.json` (per-case metrics keyed
  by `BRATS_###` pseudo-identifiers, including reference whole-tumor
  and subregion volumes computed from the reference label masks)
- `results/brats_segmentation_evaluation.md` (aggregate summary and
  named worst cases)
- `figures/brats_dice.png` (per-case Dice plot derived from the JSON)

Changes made: a classical FLAIR segmenter was run on 40 sampled cases;
per-case Dice, recall, precision, subregion recall, and reference and
predicted tumor volumes were computed and plotted. No MRI images or
label masks are included, and the source data were not otherwise
altered or redistributed.

Please cite:

- Simpson, A. L., Antonelli, M., Bakas, S., et al. (2019). A large
  annotated medical image dataset for the development and evaluation
  of segmentation algorithms. arXiv:1902.09063.
  https://arxiv.org/abs/1902.09063
- Antonelli, M., Reinke, A., Bakas, S., et al. (2022). The Medical
  Segmentation Decathlon. *Nature Communications*, 13, 4128.
  https://doi.org/10.1038/s41467-022-30695-9

BraTS lineage of Task01_BrainTumour:

- Menze, B. H., Jakab, A., Bauer, S., et al. (2015). The multimodal
  brain tumor image segmentation benchmark (BRATS). *IEEE Transactions
  on Medical Imaging*, 34(10), 1993-2024.
  https://doi.org/10.1109/TMI.2014.2377694
- Bakas, S., Akbari, H., Sotiras, A., et al. (2017). Advancing The
  Cancer Genome Atlas glioma MRI collections with expert segmentation
  labels and radiomic features. *Scientific Data*, 4, 170117.
  https://doi.org/10.1038/sdata.2017.117

## TCIA Soft-tissue-Sarcoma (CC BY 3.0)

The cross-cancer check uses the Soft-tissue-Sarcoma collection from
The Cancer Imaging Archive (TCIA). The images, radiation therapy
structures, and clinical data in that collection are licensed under
the Creative Commons Attribution 3.0 Unported License (CC BY 3.0):
https://creativecommons.org/licenses/by/3.0/

`results/sarcoma_cross_cancer_evaluation.json` contains per-patient
model predictions and extraction metadata (slice and contour counts,
mask voxel counts, voxel spacing) keyed by the collection's
`STS_###` pseudo-identifiers. The source-derived elements of that
file are shared with the attribution below under CC BY 3.0 and are
not covered by the MIT License. Changes made: radiomics features and
leave-one-out model predictions were computed by the author; no
images, contours, clinical values, or outcomes are included.

Data citation:

- Vallières, M., Freeman, C. R., Skamene, S. R., & El Naqa, I. (2015).
  A radiomics model from joint FDG-PET and MRI texture features for
  the prediction of lung metastases in soft-tissue sarcomas of the
  extremities (Soft-tissue-Sarcoma) [Data set]. The Cancer Imaging
  Archive. https://doi.org/10.7937/K9/TCIA.2015.7GO2GSKS

Publication citation:

- Vallières, M., Freeman, C. R., Skamene, S. R., & El Naqa, I. (2015).
  A radiomics model from joint FDG-PET and MRI texture features for
  the prediction of lung metastases in soft-tissue sarcomas of the
  extremities. *Physics in Medicine and Biology*, 60(14), 5471-5496.
  https://doi.org/10.1088/0031-9155/60/14/5471

## TCIA NSCLC-Radiomics (CC BY-NC 3.0)

The prognostic models were trained on the NSCLC-Radiomics collection
from TCIA. The images, segmentations, radiation therapy structures,
and clinical data in that collection are licensed under the Creative
Commons Attribution-NonCommercial 3.0 Unported License
(CC BY-NC 3.0): https://creativecommons.org/licenses/by-nc/3.0/

Derived artifacts shipped here include the locked Cox coefficients
and cohort risk distributions (`models/cox_models.json`), cohort
feature distributions (`models/cohort_feature_distributions.json`),
cohort modeling and segmentation result summaries (`results/`), and
example transcripts and reports for two public-cohort cases
(`examples/`, keyed by `LUNG1-###` pseudo-identifiers). To the extent
those artifacts incorporate or are derived from NSCLC-Radiomics data,
they are not covered by the MIT License, and reuse of the
data-derived material is subject to the CC BY-NC 3.0 terms, including
its non-commercial restriction. Changes made: radiomics features,
model coefficients, cohort distributions, and per-case model outputs
were computed by the author; no DICOM images, contours, or clinical
tables are included.

Data citation:

- Aerts, H. J. W. L., Wee, L., Rios Velazquez, E., et al. (2014).
  Data From NSCLC-Radiomics (version 4) [Data set]. The Cancer
  Imaging Archive. https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI

Publication citation:

- Aerts, H. J. W. L., Velazquez, E. R., Leijenaar, R. T. H., et al.
  (2014). Decoding tumour phenotype by noninvasive imaging using a
  quantitative radiomics approach. *Nature Communications*, 5, 4006.
  https://doi.org/10.1038/ncomms5006

## TCIA NSCLC Radiogenomics (CC BY 3.0)

The external-validation results use the NSCLC Radiogenomics
collection from TCIA, licensed under CC BY 3.0:
https://creativecommons.org/licenses/by/3.0/

The shipped external-validation summaries
(`results/external_validation.json`,
`results/external_validation.md`, and
`results/external_validation_adaptation.json`) are aggregate results
computed by applying the locked models to that cohort. The
source-derived elements are shared with the attribution below under
CC BY 3.0 and are not covered by the MIT License. No images,
segmentations, or clinical data from the collection are included.

Data citation:

- Bakr, S., Gevaert, O., Echegaray, S., et al. (2017). Data for
  NSCLC Radiogenomics (version 4) [Data set]. The Cancer Imaging
  Archive. https://doi.org/10.7937/K9/TCIA.2017.7hs46erv

Publication citation:

- Bakr, S., Gevaert, O., Echegaray, S., et al. (2018). A radiogenomic
  dataset of non-small cell lung cancer. *Scientific Data*, 5,
  180202. https://doi.org/10.1038/sdata.2018.202

## TCIA acknowledgement

The TCIA collections above were accessed through The Cancer Imaging
Archive under its Data Usage Policy
(https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/).
The data are de-identified public releases; they must not be used to
identify or contact research participants. Please also cite:

- Clark, K., Vendt, B., Smith, K., et al. (2013). The Cancer Imaging
  Archive (TCIA): maintaining and operating a public information
  repository. *Journal of Digital Imaging*, 26(6), 1045-1057.
  https://doi.org/10.1007/s10278-013-9622-7
