# Automatic Tumor Segmentation: Feasibility Evaluation

Author: Qiao Huang (qh2162)

Question: can the agent segment the tumor itself instead of relying on
the provided RTSTRUCT contour, on a CPU-only machine with no GPU?

Short answer: a classical semi-automatic baseline (one seed point)
reaches **median Dice 0.654 (IQR 0.492–0.718, mean 0.616)** against
RTSTRUCT on 20 cases spanning tumor sizes, at ~3 s/case on CPU. That is
usable as a QC / pre-contouring aid, not as a clinical contour. No
pretrained learned model was run: the suitable ones are either trained
on this very cohort (evaluation would be in-sample), too large /
GPU-oriented for this machine, or prompt-based with a stronger prior
than a seed point. Details below.

## Pretrained options assessed (not run)

| Option | What it is | Size / license | Why not run here |
|---|---|---|---|
| MONAI model zoo | No lung-tumor *segmentation* bundle exists. `lung_nodule_ct_detection` is a RetinaNet *detector* (LUNA16, bounding boxes for small nodules, Apache-2.0, ~85 MB weights). VISTA3D / NV-Segment-CT segments anatomy + some lesions but weights are ~872 MB under the NVIDIA Open Model License (research use only) and it is GPU-oriented. | 85 MB / 872 MB | Wrong task (detection, small nodules vs large GTV masses), or >500 MB with restrictive license and GPU assumptions. |
| nnU-Net, MIC-DKFZ `nnUNet_nsclc-radiomics` | ResEnc-L nnU-Net (102M parameters, patch 128×256×224) trained fold-all on 415 NSCLC-Radiomics + 88 NSCLC-Radiogenomics cases. Published cross-validation Dice 0.650 (ResEnc-L), 0.588 (default U-Net). Weights CC-BY-NC-4.0. | ~400 MB fp32 weights + PyTorch/nnU-Net install | **The evaluation cohort is its training data** — Dice on these 20 cases would be in-sample and meaningless as a generalization estimate. CPU sliding-window inference at that patch size on a 1.5-core machine is also impractical (order tens of minutes to hours per case). |
| nnU-Net, MSD Task06 Lung checkpoint | Single-fold nnU-Net v2 trained on 63 Medical Segmentation Decathlon lung-tumor cases (CC-BY-SA data). | ~120 MB checkpoint + PyTorch/nnU-Net | Genuinely external training data, so this is the most promising learned option to try next. Not run in this pass: total download (PyTorch CPU wheel + nnU-Net + checkpoint) and CPU sliding-window time (patch 80×192×160) exceed the feasibility budget for this iteration. |
| MedSAM (ViT-B) | Promptable medical SAM, Apache-2.0. | ~360 MB checkpoint + PyTorch | Needs a bounding-box prompt **per slice** — a much stronger prior than one seed point, and in this repository the box would have to come from the RTSTRUCT mask itself. 2D slice-by-slice ViT-B at 1024×1024 on CPU is tens of seconds per slice × dozens of tumor slices. |
| LiteMedSAM | TinyViT variant, 256×256 input, Apache-2.0. | ~37 MB package + PyTorch | CPU-feasible in principle and the second candidate to try next, but still bounding-box-per-slice prompting; integration + PyTorch install were out of scope for this pass. |

Note on the nnU-Net comparison: its published CV Dice 0.650 is a
per-case mean over 503 cases for a **fully automatic** model. The
classical baseline below is **semi-automatic** (seed point) with median
0.654 / mean 0.616 over 20 cases. The numbers are in a similar range but
are not directly comparable (different sample, aggregation, and prior
information). The honest reading is that GTV segmentation in this
advanced-disease cohort is hard — even a large learned model trained
in-domain cross-validates at 0.65 — and a seeded classical method is not
embarrassingly behind, while remaining clearly inferior in automation
and in its worst cases.

## Classical baseline implemented

`oncology_agent/segmentation.py`, exposed to the agent as the optional
tool `segment_tumor_auto` (with fallback to the provided mask when the
automatic mask is empty or Dice < 0.2; radiomics/Cox features still use
the provided contour).

**Prior information used: exactly one seed point inside the tumor**
(intended use: a clinician click on solid tumor; in evaluation: the
solid-tissue RTSTRUCT mask voxel closest to the mask centroid, as a
surrogate click). No bounding box, no volume, no other RTSTRUCT
information enters the algorithm. This is semi-automatic and is labeled
as such everywhere it surfaces.

Method: seeded geodesic region growing.

1. Cost image: traversal cost 1/mm in soft-tissue HU (−150…150), rising
   linearly outside (air −800 HU ≈ 7.5/mm; bone similar).
2. Geodesic distance from the seed through the cost image
   (`skimage.graph.MCP_Geometric`), on a seed-centred crop downsampled
   2× in-plane (~3 s/case on this CPU-only machine).
3. Stopping radius T ∈ 8…84 mm maximizing
   `shell_gradient(T) × T × exp(−T/35 mm)`, where `shell_gradient` is
   the mean HU gradient magnitude in the geodesic shell at distance T
   (the tumor/lung boundary is a strong-gradient shell) and the second
   factor is a gamma-shaped radius prior (mode 35 mm).
4. Prediction: soft-tissue voxels (HU −350…400) within geodesic
   distance T, seeded connected component, 2 mm closing, small-hole
   filling only (≤25% of component volume).

Two simpler classical approaches were tried and rejected with evidence:

- **HU thresholding + seeded connected component** fails
  catastrophically: soft-tissue candidate voxels form one giant
  component (tumor + chest wall + mediastinum + heart + vessels), so
  the seeded component is essentially all soft tissue (predicted
  volumes >1000 cm³, Dice <0.2). A lung-mask search region and
  morphological opening do not fix this; HU alone does not separate
  tumor from other soft tissue, and uncapped hole filling fills the
  whole lung cavity when leaked soft tissue forms a shell around it.
- **Random walker** (seed foreground, lung-air/bone background) badly
  under-segments (Dice 0.03–0.28 on development cases at practical
  settings): background air surrounds the tumor closely, so foreground
  probability collapses away from the seed.

## Evaluation

Sample: 20 patients evenly spaced by tumor-volume rank across the
422-case cohort (reference volumes 0.85–676 cm³), excluding the 5
development cases used to set the initial stopping-radius heuristic.
Disclosure: the radius-prior form was revised after failure analysis of
a first run on this same 20-case sample (an exponential prior stopped
far too early in ~half the cases, median Dice 0.597 with several
near-zero failures). The numbers below are therefore development
feasibility figures, somewhat optimistic, not an unbiased held-out
test. Reproduce with `scripts/evaluate_segmentation.py`; per-case data
in `results/segmentation_evaluation.json`.

| Metric (n=20) | Value |
|---|---|
| Dice median (IQR) | **0.654 (0.492–0.718)** |
| Dice mean (range) | 0.616 (0.250–0.865) |
| Median absolute volume error | 25.2% |
| Runtime | median 3.0 s/case, CPU only |

By size tertile (reference volume): small (0.85–33.8 cm³, n=7) median
Dice 0.649; medium (39.5–102.6 cm³, n=7) 0.684; large (119–676 cm³,
n=6) 0.681. Performance is not strongly size-dependent in this sample;
the dominant error pattern is systematic under-segmentation (typical
recall ≈0.55–0.65 at precision ≈0.75–0.90, median volume error −25%),
punctuated by leakage cases.

### Failure cases (Dice < 0.5)

| Patient | Ref → pred (cm³) | Dice | Pattern |
|---|---|---|---|
| LUNG1-285 | 119 → 26 (−78%) | 0.250 | Multifocal (GTV-1+gtv-2); seeded lesion only, early stop |
| LUNG1-373 | 76 → 82 (+7%) | 0.274 | Multifocal; volume right, location wrong (leak + missed lesion) |
| LUNG1-089 | 34 → 125 (+269%) | 0.308 | Multifocal; major leakage into adjacent soft tissue |
| LUNG1-247 | 19 → 14 (−24%) | 0.472 | Multifocal; seed region cavitary/airway-adjacent |
| LUNG1-286 | 86 → 91 (+6%) | 0.480 | Multifocal; recall 0.50 at precision 0.47 |
| LUNG1-230 | 39 → 100 (+153%) | 0.496 | Single GTV; central tumor, leakage (recall 0.88, precision 0.35) |

Five of the six worst cases are multifocal (multiple GTV ROIs): a
single seed cannot recover satellite lesions, by construction. The
remaining failure mode is leakage where tumor broadly contacts
mediastinum/chest wall/heart at identical HU — no classical cue
separates them, and the radius prior only bounds the leak. Best cases
(Dice 0.85–0.87: LUNG1-034, LUNG1-023, LUNG1-257) are large, solid,
well-demarcated masses.

## Limitations and what production would use

- Semi-automatic: needs a seed click; multifocal disease needs one seed
  per lesion (or a detector). Ground-glass / very low-density tumor and
  adjacent atelectasis/consolidation will be mis-segmented. The
  stopping-radius heuristic is tuned on this cohort's development cases
  and failure analysis; expect degradation elsewhere.
- Dice 0.65 median with worst cases at 0.25 is **not** a clinical
  contour and must not feed the Cox model as if it were the RTSTRUCT
  GTV: the prognostic models were trained on provided contours, and
  feature distributions from auto-masks (systematically ~25% smaller
  volume) would shift. In this repository the tool is QC/feasibility
  only, with fallback to the provided mask.
- Production path: a learned segmenter — nnU-Net (ResEnc) or MedSAM
  fine-tuned on in-domain GTV contours — with GPU inference,
  test-time augmentation / ensembling, uncertainty or Dice-proxy QC
  with human review of low-confidence cases, and prospective validation
  on a stage-matched external cohort before any downstream use. The
  MSD Task06 nnU-Net checkpoint and LiteMedSAM (with detector- or
  click-derived box prompts) are the cheapest next experiments; the
  in-domain nnU-Net CV Dice of 0.65 also sets expectations: even the
  production model needs human correction in this disease setting.
