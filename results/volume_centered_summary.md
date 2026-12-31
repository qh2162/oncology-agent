# Volume-centered scientific update (Phase 3D/3E/4B-1)

Dated addendum, 2026-12-31. Historical headline numbers are preserved;
this summary versions the later analyses separately and does not replace
them. Aggregate results only: no participant-level data, predictions, or
imaging data are included.

## Internal discrimination is volume-centered (Phase 3D)

Primary cohort: TCIA NSCLC-Radiomics, n=422, 373 events. Pooled
out-of-fold (OOF) C-indices under the reproduction protocol (historical
lambda grid, shared seed-42 outer folds; paired patient-level bootstrap,
1,000 replicates):

| Model | Pooled OOF C |
|---|---:|
| M1 clinical | 0.5496 |
| M2 log-volume alone | 0.6070 |
| M3 clinical + log-volume | 0.5975 |
| M5 clinical + 46-feature radiomics | 0.6064 |

Paired contrasts: M5 vs M1 delta C +0.0568 [0.018, 0.094]; M3 vs M1
+0.0480 [0.020, 0.076]; **M5 vs M3 +0.0088 [-0.016, 0.034]**. These
intervals come from a patient-level bootstrap conditional on the fixed
out-of-fold predictions; they do not capture full retraining
variability (fold assignment, feature selection, tuning, and model
fitting would add further uncertainty).

Clinical + radiomics showed higher observed internal discrimination
than clinical alone; **radiomics beyond clinical + log-volume is not
established**. Log-volume alone (C 0.6070) showed similar observed
discrimination to clinical + 46-feature radiomics (C 0.6064); this is
not an equivalence finding. The pattern is consistent with a
volume-centered imaging signal as a research hypothesis; it does not
establish that non-volume features lack prognostic value. Under the
harmonized-lambda sensitivity protocol M5 is 0.5973 and M5 vs M3 is
-0.0003 [-0.029, 0.030], the same reading.

## Simulated required-N advantage is absent without an imaging increment (Phase 3E)

Conditional simulation findings under the prespecified data-generating
processes; **not demonstrated clinical-trial benefits**. Required N at
80% power (HR 0.75), component-based PROCOVA v2 simulation:

| Scenario | P0 unadjusted | P3 clinical + log-volume | P4 clinical + custom46 |
|---|---:|---:|---:|
| Main (strong volume) | 656 | 618 | 602 |
| No incremental imaging | 642 | 604 | 603 |

Under the no-incremental-imaging scenario (radiomics-residual
coefficient set to 0) the estimated P4 advantage over P3 was
1 patient, consistent with a DGP containing no radiomics increment;
no material simulated advantage was produced in that scenario. All
required-N differences in this section are conditional simulation
estimates, and any such saving would depend on score transport and
case-mix match.

## No imaging increment externally; absolute risk does not transport (Phase 4B-1)

**Previously exposed external re-analysis — not untouched confirmatory
validation.** Locked models applied without modification, refitting, or
recalibration to the TCIA NSCLC Radiogenomics SEG subset (n=144,
51 deaths):

| Model | C-index |
|---|---:|
| M1 clinical | 0.6596 |
| M2 log-volume alone | 0.6177 |
| M3 clinical + log-volume | 0.6435 |
| M5 clinical + 46-feature radiomics | 0.6369 |

Primary M3 vs M1 delta C -0.016 [-0.090, 0.060]; key secondary M5 vs M3
-0.007 [-0.052, 0.041]. **No imaging increment is demonstrated
externally**, and clinical-only had the highest observed C-index
among the models evaluated here. Absolute risk does not transport for any model: **2.1-2.8x
mortality overprediction** across models and horizons (365/730/1095
days), with Brier scores worse than the Kaplan-Meier null at every
horizon. Ranking and calibration transport are separate findings.
Precision is limited (51 deaths): equivalence is not established, and
small benefits or harms remain compatible with the data.

## Reading

The internal imaging signal was largely volume-centered, while in
this external early-stage surgical cohort the clinical model showed
the highest observed discrimination. This neither establishes that
non-volume features lack value nor establishes volume as a
transportable increment. A confirmatory evaluation would require an
untouched cohort with locked models applied exactly as here; an event
count alone (for example, 100 deaths) is not a sufficient
statistical-power guarantee, because power also depends on the target
effect size, censoring, case mix, and the analysis plan.

Research demonstration on public data. Not a medical device and not
clinical advice.
