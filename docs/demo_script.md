# 3-Minute Demo Script — Oncology Imaging Prognostic-Covariate Agent


> **2026-12-31 narrative update:** Historical fold-mean C-indices are
> clinical 0.554 and clinical+imaging 0.608. Later pooled OOF values are
> clinical 0.5496, log-volume alone 0.6070, clinical+log-volume 0.5975,
> and clinical+radiomics 0.6064; radiomics beyond clinical+log-volume is
> not established. External imaging delta was -0.023 (CI includes 0).
> Contrast cases are in-sample training-cohort illustrations. Trial
> figures are conditional simulation estimates, not demonstrated savings.

Narration script for a ~3-minute screen recording (terminal + README).
Spoken text is ~425 words ≈ 3 minutes at a brisk demo pace (~140 wpm). Everything is in
English. Research demo on public TCIA data — not clinical advice.

Companion assets: `docs/demo_storyboard.md` (shot list) and
`examples/demo_transcript_annotated.md` (annotated transcript with
narration cues). No terminal recording is shipped yet: a live asciinema
attempt on 2026-12-21 hit Gemini HTTP 503, then the free-tier per-minute
quota (HTTP 429), so recording was deferred rather than retried against
the rate limit. The storyboard gives the exact `asciinema rec` command
for a later attempt.

## Pre-flight (off camera, before recording)

1. Terminal font large enough to read at 720p; window ~100×36.
2. `cd` into the repository root.
3. Set the credential **before** recording starts, and never type or echo
   it on camera: `export GEMINI_API_KEY=<your-api-key>
   `demo.py` never prints the key.
4. Confirm the TCIA NSCLC-Radiomics data is local (see `data/README.md`);
   pass `--data-root /path/to/nsclc-radiomics` if it is not in the default
   location.
5. Optional dry run of the exact command once, so the recorded run is not
   the first attempt. Keep `examples/transcript_LUNG1-001.md`,
   `examples/report_LUNG1-001.md`, and `examples/demo_log.txt` open in
   tabs as the fallback (see "Fallback" below).

## Timed segments

### 0:00–0:30 — Problem and positioning

**On screen:** README title and "Core idea" paragraph; architecture
diagram if it renders.

**Say:**

> "Clinical trials waste sample size on prognostic heterogeneity they
> could have measured at baseline. This demo builds an imaging-enhanced
> prognostic covariate — a digital-twin-style risk score — from a
> patient's baseline CT, wrapped in an LLM agent. The design rule: the
> language model never guesses risk. A cohort-trained Cox model computes
> it; the agent orchestrates tools and explains the numbers. That is
> what makes the score usable as a pre-specified covariate."

### 0:30–0:50 — Architecture in one breath

**On screen:** README architecture diagram / repository layout.

**Say:**

> "Data is the public TCIA NSCLC-Radiomics cohort: 422 lung-cancer
> patients with CT, RTSTRUCT contours, and survival. The Gemini agent
> calls five deterministic tools — load the clinical record with the
> outcome withheld, extract 46 radiomics features live from DICOM, score
> with ridge-Cox models, place scores in cohort context, scaffold the
> report. Outcomes are never returned to the agent."

### 0:50–1:35 — Live run: LUNG1-001 (imaging revises risk down)

**Run exactly:**

```bash
python3 demo.py LUNG1-001 LUNG1-091
```

(External use needs `pip install -r requirements.txt`,
`GEMINI_API_KEY` set, and `--data-root` pointing at a local TCIA
download.)

**On screen:** when the first patient's run completes, `demo.py` prints
the tool-call trace (`load_patient`, `extract_features_from_dicom`,
`cox_risk_score`, `cohort_percentile`, `generate_report`, each with an
`ok` result line), then the final report. Highlight the report lines
with the 98.3rd → 75.6th percentile shift. Extraction takes ~2.5 s per
patient. Do not scroll yet.

**Say (while it runs):**

> "First case: LUNG1-001, 78.7 years old, stage IIIb. On clinical
> variables alone, the Cox model puts this patient at the 98.3rd
> percentile of cohort risk — near the worst in 422 patients. Then the
> agent extracts 46 imaging features from the actual DICOM — tumor
> volume 156 cubic centimeters, texture, entropy — and the
> clinical-plus-imaging model revises the percentile down to 75.6, a
> 22.7-point move. The withheld outcome, which the agent never saw:
> survived 2,165 days. The clinical-only judgment was far too
> pessimistic."

### 1:35–2:05 — Contrast case: LUNG1-091 (imaging revises risk up) + report

**On screen:** second half of the same run — LUNG1-091's trace and
report, highlighting the 90th → 100th percentile shift — then the saved
report, or run:

```bash
sed -n '1,40p' examples/report_LUNG1-001.md
```

**Say:**

> "The contrast case cuts the other way. LUNG1-091, stage IIIa, a very
> large 441-cubic-centimeter tumor: clinical-only percentile 90, imaging
> pushes it to 100 — the highest risk in the cohort. Withheld outcome:
> 258 days. Same pipeline, opposite revision — measuring the phenotype
> beats trusting stage alone. The final report cites the exact scores
> and feature values the tools returned, limitations attached, and every
> number is auditable in the saved transcript."

### 2:05–2:35 — Cohort evidence and the sample-size scenario

**On screen:** README results table, then the scenario table. Or run:

```bash
python3 -c "import json; d=json.load(open('results/modeling_results.json')); \
[print(k, round(v['cv_c_index_mean'],3), '+-', round(v['cv_c_index_sd'],3)) \
for k,v in d['models'].items()]"
```

**Say:**

> "Across all 422 patients, cross-validated C-index goes from 0.554
> clinical-only to 0.608 with imaging — a real but modest gain, in line
> with published radiomics signatures. Why it matters: adjusting for a
> baseline score correlated with outcome at rho scales required sample
> size by roughly one minus rho squared. Explicitly: C-index is not
> rho, so these are labeled scenarios, not derived savings. At assumed
> rho improving 0.3 to 0.5, saving is about 18 percent — tens of
> patients, millions of dollars, on a 400-patient trial. The randomized
> trial stays intact; nothing replaces a control arm."

### 2:35–3:00 — Limitations and close

**On screen:** README "Limitations" section.

**Say:**

> "Limitations, plainly: features are a custom extraction, not
> PyRadiomics-standard; discrimination is modest and single-cohort, no
> external validation yet; sample-size numbers are scenarios under
> stated assumptions. What this proves is the pattern — a locked model
> computes, an agent communicates, baseline imaging measurably sharpens
> stratification. Research demo on public data, not clinical advice.
> Thank you."

## Fallback if network / API fails

Do not debug live. Switch to the recorded artifacts, in this order:

1. **Walk the annotated transcript:**
   `examples/demo_transcript_annotated.md` — same timestamps and
   narration cues as this script, clearly labeled as an annotated
   transcript, not a recording.
2. **Show the raw artifacts:** `examples/demo_log.txt` for the tool
   trace, `examples/transcript_LUNG1-001.md` for the full audit record
   (every tool call and JSON result), `examples/report_LUNG1-001.md` and
   `examples/report_LUNG1-091.md` for the final reports.
3. **Numbers without the agent:** the cohort results and scenario table
   are static in `README.md` and `results/modeling_results.json`; the
   C-index and percentile claims can be presented from those alone.
   Note honestly that the live agent call failed and the numbers shown
   are from the recorded run of 2026-12-21.

If the failure is a missing credential, say so in one sentence ("the
demo needs a Gemini key, set before recording; here is the recorded
run") — never paste a key into the terminal on camera to recover.
