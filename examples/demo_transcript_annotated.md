# Annotated Demo Transcript


> **2026-12-31 narrative update:** Historical fold-mean C-indices are
> clinical 0.554 and clinical+imaging 0.608. Later pooled OOF values are
> clinical 0.5496, log-volume alone 0.6070, clinical+log-volume 0.5975,
> and clinical+radiomics 0.6064; radiomics beyond clinical+log-volume is
> not established. External imaging delta was -0.023 (CI includes 0).
> Contrast cases are in-sample training-cohort illustrations. Trial
> figures are conditional simulation estimates, not demonstrated savings.

> **What this is:** a clean, annotated transcript assembled from the real
> recorded run of 2026-12-21 (`examples/demo_log.txt`,
> `examples/transcript_LUNG1-001.md`, `examples/transcript_LUNG1-091.md`,
> `examples/report_LUNG1-001.md`, `examples/report_LUNG1-091.md`), with
> demo timestamps and narration cues aligned to `docs/demo_script.md`.
> **Update 2026-12-21:** a real terminal recording is now shipped as
> `examples/demo.cast` (asciinema; playback:
> `asciinema play examples/demo.cast`), with a plain-text capture in
> `examples/demo_terminal_capture.txt`. The recorded run executed the
> two cases as separate commands with a 75-second pause between them
> (free-tier rate limit; compressed in playback) and regenerated
> `examples/transcript_*.md` and `examples/report_*.md`; the numbers
> below are unchanged. This file remains the annotated narration
> companion to that recording. Console blocks below follow the real `demo.py` output format
> (tool-call trace, then final report, then saved-file lines); report
> bodies are summarized in the annotations rather than reproduced.
>
> All numbers below are copied from the recorded run. Survival outcomes
> were withheld from the agent and are shown only as a post-hoc sanity
> check. Research demo on public TCIA NSCLC-Radiomics data — not
> clinical advice.

## 0:00–0:30 — Problem and positioning

*[Screen: README title, "Core idea" paragraph, architecture diagram.]*

Narration cue: prognostic heterogeneity wastes trial sample size; this
is an imaging-enhanced prognostic covariate (digital-twin-style risk
score) from baseline CT, wrapped in an LLM agent. The Cox model
calculates, the agent communicates — the LLM never guesses risk.

## 0:30–0:50 — Architecture

*[Screen: README architecture diagram.]*

Narration cue: TCIA NSCLC-Radiomics, 422 patients, CT + RTSTRUCT +
survival. Five deterministic tools; outcomes never returned to the agent:
`load_patient` → `extract_features_from_dicom` → `cox_risk_score` →
`cohort_percentile` → `generate_report`.

## 0:50–1:35 — Live run, case 1: LUNG1-001 (risk revised down)

*[Screen: terminal. Command typed and run:]*

```console
$ python3 demo.py LUNG1-001 LUNG1-091

========================================================================
LUNG1-001: DICOM -> features -> Cox -> Agent report
========================================================================
[tool call] load_patient({'patient_id': 'LUNG1-001'})
[tool result] load_patient: ok (0.0s)
[tool call] extract_features_from_dicom({'patient_id': 'LUNG1-001'})
[tool result] extract_features_from_dicom: ok (2.4s)
[tool call] cox_risk_score({'patient_id': 'LUNG1-001'})
[tool result] cox_risk_score: ok (0.0s)
[tool call] cohort_percentile({'patient_id': 'LUNG1-001'})
[tool result] cohort_percentile: ok (0.0s)
[tool call] generate_report({'patient_id': 'LUNG1-001'})
[tool result] generate_report: ok (0.0s)

--- final report ---
[report body: see annotations below and examples/report_LUNG1-001.md]

[saved] examples/transcript_LUNG1-001.md
[saved] examples/report_LUNG1-001.md
```

Annotations (from `transcript_LUNG1-001.md`):

- `load_patient`: age 78.75, male, large-cell histology, T2 N3 M0,
  overall stage IIIb. Tool result carries the note "survival outcome
  withheld from the agent".
- `extract_features_from_dicom`: 46 features live from DICOM in 2.4 s —
  134 CT slices, GTV-1 mask of 54,639 voxels, tumor volume 156.32 cm³
  (82.7th cohort percentile; median 60.76), max diameter 94.73 mm,
  intensity entropy 3.43 (34.1st percentile), GLCM contrast 10.80
  (78.9th percentile).
- `cox_risk_score`: clinical-only risk score 0.3732, hazard ratio vs.
  cohort median 1.447, **98.3rd percentile** → clinical+imaging risk
  score 0.133, HR 1.159, **75.6th percentile**. Imaging shift:
  **−22.7 points**.
- Narration cue: clinical variables alone say "near-worst in cohort";
  measured imaging phenotype tempers that judgment. Withheld outcome
  (agent never saw it): survived 2,165 days.

## 1:35–2:05 — Contrast case: LUNG1-091 (risk revised up) + report

*[Screen: second half of the same run, then the saved report.]*

```console
========================================================================
LUNG1-091: DICOM -> features -> Cox -> Agent report
========================================================================
[tool call] load_patient({'patient_id': 'LUNG1-091'})
[tool result] load_patient: ok (0.0s)
[tool call] extract_features_from_dicom({'patient_id': 'LUNG1-091'})
[tool result] extract_features_from_dicom: ok (2.39s)
[tool call] cox_risk_score({'patient_id': 'LUNG1-091'})
[tool result] cox_risk_score: ok (0.0s)
[tool call] cohort_percentile({'patient_id': 'LUNG1-091'})
[tool result] cohort_percentile: ok (0.0s)
[tool call] generate_report({'patient_id': 'LUNG1-091'})
[tool result] generate_report: ok (0.0s)

--- final report ---
[report body: see annotations below and examples/report_LUNG1-091.md]

[saved] examples/transcript_LUNG1-091.md
[saved] examples/report_LUNG1-091.md
```

Annotations (from `report_LUNG1-091.md`):

- Age 76.4, male, T3 N2 M0, overall stage IIIa; 135 CT slices, three
  GTV structures, 154,056 mask voxels.
- Tumor volume 441.15 cm³ (98.6th percentile), max diameter 139.71 mm,
  mean HU 70.27 (99.1st percentile), intensity entropy 2.39 (3.8th
  percentile).
- Clinical-only: risk score 0.2683, HR 1.302, **90th percentile** →
  clinical+imaging: risk score 0.8318, HR 2.330, **100th percentile**
  (highest in cohort). Imaging shift: **+10 points**.
- Withheld outcome: survived 258 days.
- Narration cue: same pipeline, opposite revision — measuring the
  phenotype beats trusting stage alone. The agent's report cites exact
  tool-returned values; the full audit record is the saved transcript.

## 2:05–2:35 — Cohort evidence and sample-size scenario

*[Screen: README results table and scenario table.]*

- Ridge-Cox, 5-fold CV, n=422, 373 events: clinical-only C-index
  **0.554 ± 0.027**; imaging-only 0.597 ± 0.031; clinical+imaging
  **0.608 ± 0.029**. Historical fold-mean gain **+0.054** (paired fold gain
  +0.054 ± 0.029); later volume-centered analysis does not establish
  radiomics beyond clinical + log-volume.
- Sample-size logic: adjusting for a baseline prognostic score
  correlated with outcome at ρ scales residual variance, and roughly the
  required sample size, by (1 − ρ²). **C-index is not ρ** — the table is
  assumption-based scenarios, not derived savings:

  | Assumed ρ (clinical) | Assumed ρ (clinical+imaging) | Relative sample size | Approx. saving |
  |---|---|---|---|
  | 0.2 | 0.3 | 0.948 | 5.2% |
  | 0.3 | 0.4 | 0.923 | 7.7% |
  | 0.3 | 0.5 | 0.824 | 17.6% |
  | 0.4 | 0.5 | 0.893 | 10.7% |
  | 0.4 | 0.6 | 0.762 | 23.8% |

- Narration cue: these are conditional scenarios, not demonstrated
  savings; external non-replication means transport must be shown first. The randomized trial stays intact;
  nothing replaces a control arm.

## 2:35–3:00 — Limitations and close

*[Screen: README "Limitations" section.]*

- Imaging features are a custom extraction, not PyRadiomics-standard
  (PyRadiomics would not build on Python 3.12 in the dev environment);
  definitions are fixed and shared between training and live extraction,
  but values are not directly comparable to PyRadiomics output.
- Predictive power is modest; external locked-model validation did not
  demonstrate an imaging increment (delta -0.023, CI includes 0), and
  contrast cases are in-sample illustrations.
- C-index ≠ ρ: sample-size rows are labeled scenarios under assumed
  correlations.
- Four of the 421 extraction-accepted historical cohort cases (of
  422 participants; one case is rejected for a duplicate slice
  position) have slice gaps, 28 gaps in total; volume-type features
  for those cases run slightly low.
- Research demo on public data. Not a medical device, not clinical
  advice.

Narration cue: what the demo proves is the pattern — a locked
statistical model computes, an agent communicates, and the historical
imaging score moves in-sample percentiles, while volume-centered and
external results bound any incremental claim.
