# The Model Computes, the VLM Communicates, the Trial Saves Patients

> **2026-12-31 volume-centered update:** This overview preserves the
> historical narrative and numbers. Later re-analysis bounds them:
> pooled OOF clinical 0.5496, log-volume alone 0.6070, clinical +
> log-volume 0.5975, clinical + radiomics 0.6064; radiomics beyond
> clinical + log-volume is not established (M5-M3 +0.0088,
> 95% CI [-0.016, 0.034], conditional on fixed OOF predictions).
> External locked-model delta was -0.023 (CI includes 0), with
> 2.1-2.8x mortality overprediction in the later re-analysis. Trial
> sample-size figures below are conditional simulation estimates, not
> demonstrated savings. See `../results/volume_centered_summary.md`.

*Qiao Huang (qh2162)*

I built three connected projects around one question: what is an imaging-based prognostic score worth in oncology, and where should a large language model sit in that pipeline? My answer is a division of labor. A trained model should compute the risk; a vision-language model (VLM) or agent should communicate it. And the score's simulated value in a randomized trial was modest under the historical assumptions — about a 7% conditional sample-size saving for a survival endpoint, not a demonstrated saving.

This post ties the three repositories together: [oncology-agent](https://github.com/qh2162/oncology-agent), [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval), and [procova-simulation](https://github.com/qh2162/procova-simulation). All three use the same public cohort, TCIA NSCLC-Radiomics: 422 non-small-cell lung cancer patients with CT imaging, RTSTRUCT tumor contours, clinical variables, and survival outcomes (373 events). Everything here is research on public data, not clinical advice.

## Why I started here

Two ideas are often blurred together. The first is prognostic covariate adjustment: if a baseline score predicts outcome, adjusting a randomized trial's analysis for that prespecified score can improve efficiency without touching the randomized comparison or replacing the control arm. That is the logic behind PROCOVA-style adjustment, provided the model is locked, derived from external data, and prespecified. The second idea is that a general-purpose VLM can look at a scan and tell you how sick the patient is. That is an appealing interface, but it is not a measurement instrument, and it is not a locked, validated covariate. I wanted to test both ideas on the same data, with numbers I could defend.

## 1. A prognostic score, driven by an agent

In [oncology-agent](https://github.com/qh2162/oncology-agent), I trained ridge-penalized Cox models and wrapped them in a function-calling agent. The agent loads a patient's clinical data (outcome withheld), extracts 46 radiomics features live from the CT and RTSTRUCT DICOM, scores the patient, places that score in cohort context, and produces a structured report. The key design choice is what the language model does *not* do: it never guesses the risk. Deterministic tools measure and model; the agent orchestrates them and explains the output.

With historical 5-fold cross-validation, clinical-only (age, T, N, M, sex) reached fold-mean C-index 0.554, imaging alone 0.597, and clinical plus imaging **0.608** — a fold-mean gain of +0.054. Pooled OOF values in the later volume-centered protocol were clinical 0.5496, log-volume alone 0.6070, clinical + log-volume 0.5975, and clinical + radiomics 0.6064, so radiomics beyond clinical + log-volume is not established. Much of this post is about what a signal of this strength can and cannot buy.

Two checks mattered to me. First, my 46 features are a custom extraction, so I re-extracted all 422 patients with PyRadiomics (107 original-image features) and reran the identical protocol. Standard features gave essentially the same result: imaging-only 0.603, clinical-plus-imaging 0.608, again +0.054. The custom extraction was not inflating the finding. Second, individual patients: for LUNG1-001, imaging moved the risk percentile from 98.3 down to 75.6 (that patient survived 2,165 days); for LUNG1-091, with a 441 cm³ tumor, it moved the percentile from 90.0 up to 100 (survived 258 days). Outcomes were withheld from the agent in both cases, but both patients are training-cohort members, the locked model was fit on all 422 including them, and percentiles include the patient. These are in-sample illustrations of score movement in both directions, not validation.

## 2. What a VLM sees when it looks at a tumor

If the architecture rests on the claim that a VLM should communicate rather than compute, I should test it directly. In [medical-vlm-eval](https://github.com/qh2162/medical-vlm-eval), I sampled 40 patients stratified by tumor-volume quintile (3.2–462 cm³), rendered the largest-tumor axial slice with contour and a 5 cm scale bar, and asked a general-purpose VLM structured questions about size, texture, location, and risk, scored against measured ground truth, the Cox percentile, and survival. The contour and scale bar make this a best-case setup.

The pattern was consistent: good ranking, poor absolute judgment. Estimated tumor volume correlated with measured volume at Spearman ρ = 0.85, yet the median estimate was only 0.54 times the true volume, and only 58% of estimates fell within a factor of two. Diameter estimates correlated at ρ = 0.61 but were biased by −2.6 cm — every single one was below the measured diameter. The VLM appears to size the dominant mass rather than the full contoured extent, and its estimates compress toward typical values as tumors get large.

Texture and location were near chance: heterogeneity correlated at ρ = −0.05 with measured intensity standard deviation and ρ = −0.14 with entropy; spiculation at ρ = −0.14 with sphericity. Asked which side of the image the tumor was on, the VLM was right 40% of the time and answered "left half" for 30 of 40 patients. Its risk impressions correlated with the Cox percentile at ρ = 0.64, but with mean absolute error of 19.5 percentile points, bias +8.4, and every impression squeezed into 40–75 — it never used the tails, precisely where stratification matters. Mean stated confidence was 0.92, uncorrelated with error (ρ = −0.11). The confidence is decorative.

Then came the result that justified the architecture. Given the structured feature table for 6 patients, the VLM wrote prognostic reports containing 64 numeric claims, **zero unsupported** by the source values. When numbers are computed for it, it communicates them faithfully. The failure mode is upstream — perception and quantification — not narration. That is the empirical basis for keeping the Cox model in charge of the arithmetic.

## 3. What the score is worth inside a trial

A C-index gain is not a sample-size saving. In [procova-simulation](https://github.com/qh2162/procova-simulation), I ran a prespecified plasmode simulation: cross-fitted scores for all 422 patients (no score from a model that saw that patient's outcome), bootstrap resampling, 1:1 randomization, survival from a proportional-hazards model calibrated to the cohort, and Cox analyses with and without adjustment for the locked score.

At a true hazard ratio of 0.75, adjusting for the clinical-plus-imaging score raised power by about +1.5 to +3.7 percentage points across trial sizes from 200 to 1,000 patients. In conditional simulation terms, that was an estimated saving of about **7%**: 569 patients instead of 614 for 80% power. Clinical-score adjustment alone saved only about 1% (610 patients) in that historical simulation; later volume-centered simulation found no material radiomics advantage under a no-incremental-imaging scenario (603 vs 604 required N). Enrolling only the top-50% risk half saved about 13% of enrolled patients (536), and enrichment plus adjustment about 17% (512) — but at the cost of screening roughly twice as many patients and narrowing the population the result applies to. Type I error stayed at the nominal 5% for every method, which is the key regulatory requirement for a locked, externally derived score.

Why is the survival saving smaller than the familiar (1 − ρ²) formula suggests? In a Cox model, adjustment does not shrink the standard error — mine was essentially unchanged (0.1037 vs 0.1039 at N = 600). The gain comes from the estimand: the unadjusted model estimates a marginal hazard ratio attenuated toward 1 (mean 0.757 when the true conditional value was 0.75), while the adjusted model recovers the conditional value (0.750). Adjusted and unadjusted analyses estimate different quantities, and a trial should prespecify which one it wants. I also ran the continuous-endpoint version head-to-head, the setting most PROCOVA material describes. Anchoring correlation to the score's measured strength (ρ ≈ 0.3) gave about 10% (458 vs 507 patients); the often-quoted ~25% required ρ = 0.5, which nothing in this cohort supports. Those historical figures are conditional simulation estimates under their data-generating processes, not defensible planning numbers without transportable incremental signal.

## What failed, and what it taught me

The most important result in the whole chain is a failure. I applied the locked Cox models, unchanged, to an external cohort, TCIA NSCLC Radiogenomics (144 patients, 51 deaths). The imaging gain did not replicate: clinical-only scored 0.660 externally, clinical-plus-imaging 0.637, a delta of −0.023 with a confidence interval that includes zero. Harm is not established, but benefit is not demonstrated either.

The reason is case-mix: advanced-stage radiotherapy patients with large tumors (median 60.8 cm³, 88% deaths) versus early-stage surgical patients (115 of 144 node-negative, median 8.1 cm³). Many imaging inputs fall outside the training range, while stage separates better. Prespecified domain-adaptation strategies — harmonization, winsorizing, transfer refits, pooled training, all estimated without leaking test outcomes — no imaging adaptation strategy beat locked clinical-only externally (the diagnostic clinical-only refit, 0.671, is a refit rather than a locked adaptation). Recalibration estimated on the external cohort aligned absolute risk there (predicted 2-year mortality 0.551 locked, 0.203 recalibrated, 0.205 observed), but that is target-cohort refitting, not calibration transport, and it cannot change discrimination. A score is only worth its saving in a population resembling its training cohort.

The VLM lesson is complementary: ranking is not measuring. A system that orders tumors at ρ = 0.85 while underestimating volume by nearly half and reporting 0.92 confidence regardless of error will produce fluent, plausible, wrong numbers if allowed to quantify. The fix is architectural: give it computed values, constrain it to communicate them, and audit the output.

## Limitations

Three projects, one cohort of 422 patients — the limits follow. The historical fold-mean signal is modest (0.608; pooled OOF clinical+radiomics 0.6064, log-volume alone 0.6070) and an external imaging increment was not demonstrated across case-mix. The VLM study is one model, one slice per patient, n = 40: directional estimates, wide intervals; the compression and confidence pattern is the finding to retest. The simulation is a plasmode assuming log-hazard linear in the score, proportional hazards, and a trial population resembling the training cohort; if the score does not transport, the saving shrinks toward zero (its negative control confirms no benefit is manufactured where imaging carries no signal). The continuous outcome was simulated, not observed. None of this is a medical device or a design recommendation for a specific study.

## What's next

First, a stronger, better-transporting model is worth materially more: a score with a 1.5× stronger calibration slope roughly doubled the adjustment gain in simulation, so model quality and validation in a matched case-mix are where the leverage is. Second, rerun the VLM evaluation with multi-slice or 3D input and more than one model, to see whether compression and confidence patterns persist when perception gets easier. Third, segmentation is the agent's weakest link: a classical seeded segmenter reached tuned-on-sample median Dice 0.654 against the union of provided GTV contours (0.597 before failure-analysis revision on the same 20 cases; reference-mask-derived seed) — a feasibility aid, not a clinical contour, and its masks do not feed the Cox model. A properly validated learned segmenter, evaluated out-of-sample, would make the pipeline honest end to end.

I wanted a clean story about imaging, agents, and smaller trials. What I have is more useful: a modest score, a clear division of labor, a conditional simulated saving that later volume-centered and external results do not establish as an imaging-specific benefit, and a failure marking where the approach stops working. That is the version I can defend, number by number, in the three repositories above.
