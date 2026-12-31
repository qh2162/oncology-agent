"""Cross-cancer transport check on TCIA Soft-tissue-Sarcoma (MRI).

Question: does the radiomics approach behind the NSCLC CT prognostic
score carry signal in a different cancer, modality, and endpoint?
Cohort: TCIA Soft-tissue-Sarcoma (51 extremity soft-tissue sarcoma
patients, pre-treatment FDG-PET/CT + MRI, CC BY 3.0, public download,
no registration; DOI 10.7937/K9/TCIA.2015.7GO2GSKS). Endpoint: lung
metastasis development during follow-up (19/51), as in Vallieres et
al., Phys Med Biol 2015. This is a binary endpoint, not survival, and
the imaging is T2 fat-suppressed / STIR MRI, not CT -- both differences
are the point of the check and are stated wherever numbers are quoted.

Method: GTV_Mass contours (expert RTSTRUCT; GTV_Edema excluded) on the
T2FS (26 patients) or STIR (25) series each contour references.
Analogous shape / first-order / GLCM features to the NSCLC pipeline,
with MRI robust z-score intensity normalization. Ridge-penalized
logistic regression (pre-specified lambda, no feature selection),
clinical-only vs imaging-only vs combined, leave-one-out CV plus
repeated stratified 5-fold; preprocessing refit inside every fold.

The locked NSCLC Cox score is deliberately NOT transported: its
intensity features are defined on CT Hounsfield units, its clinical
inputs (T/N/M stage) do not exist here, and it predicts overall
survival, not lung metastasis. A number produced by forcing MRI
z-scores through HU coefficients would not mean anything.

Downloads only the needed series (51 MR + 51 RTSTRUCT, ~290 MB) via
the public NBIA API plus the clinical spreadsheet; cached under
``data/soft_tissue_sarcoma/`` (git-ignored).

Usage:
    python scripts/evaluate_sarcoma_cross_cancer.py

Requires openpyxl (evaluation-only dependency, not a runtime dep):
    pip install openpyxl

Writes results/sarcoma_cross_cancer_evaluation.json.
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.cross_cancer import (  # noqa: E402
    auc_score,
    loo_folds,
    mask_features,
    oof_predictions,
    robust_zscore,
    stratified_folds,
)

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "data" / "soft_tissue_sarcoma"
NBIA = "https://services.cancerimagingarchive.net/nbia-api/services/v1"
CLINICAL_URL = (
    "https://wiki.cancerimagingarchive.net/download/attachments/21266533/"
    "INFOclinical_STS.xlsx?version=1&modificationDate=1452628070860&api=v2"
)
SEED = 42
LAMBDA_HEADLINE = 10.0
LAMBDA_GRID = [0.1, 1.0, 10.0, 100.0]
N_BOOTSTRAP = 2000
N_REPEATS_5FOLD = 200


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310 (fixed TCIA hosts)
        return resp.read()


def ensure_data() -> None:
    """Download clinical table, RTSTRUCTs, and referenced MR series if absent."""
    (CACHE / "mr").mkdir(parents=True, exist_ok=True)
    (CACHE / "rt").mkdir(parents=True, exist_ok=True)
    if not (CACHE / "clinical.xlsx").exists():
        (CACHE / "clinical.xlsx").write_bytes(_get(CLINICAL_URL))
    if not (CACHE / "series.json").exists():
        (CACHE / "series.json").write_bytes(
            _get(f"{NBIA}/getSeries?Collection=Soft-tissue-Sarcoma")
        )
    series = json.loads((CACHE / "series.json").read_text(encoding="utf-8"))
    rt_series = [
        s for s in series if s["SeriesDescription"] in ("RTstruct_T2FS", "RTstruct_STIR")
    ]
    assert len(rt_series) == 51, f"expected 51 RTSTRUCT series, got {len(rt_series)}"
    for s in rt_series:
        pid = s["PatientID"]
        rt_path = CACHE / "rt" / f"{pid}.dcm"
        if not rt_path.exists():
            url = f"{NBIA}/getImage?SeriesInstanceUID={s['SeriesInstanceUID']}"
            z = zipfile.ZipFile(io.BytesIO(_get(url)))
            name = [n for n in z.namelist() if n.lower().endswith(".dcm")][0]
            rt_path.write_bytes(z.read(name))
        mr_dir = CACHE / "mr" / pid
        if mr_dir.is_dir() and any(mr_dir.glob("*.dcm")):
            continue
        ref_uid = referenced_series_uid(rt_path)
        z = zipfile.ZipFile(io.BytesIO(_get(f"{NBIA}/getImage?SeriesInstanceUID={ref_uid}")))
        mr_dir.mkdir(parents=True, exist_ok=True)
        for name in z.namelist():
            if name.lower().endswith(".dcm"):
                (mr_dir / Path(name).name).write_bytes(z.read(name))
        print(f"downloaded {pid}", flush=True)


def referenced_series_uid(rt_path: Path) -> str:
    import pydicom

    rt = pydicom.dcmread(str(rt_path), stop_before_pixels=True)
    for forr in rt.ReferencedFrameOfReferenceSequence:
        for study in forr.RTReferencedStudySequence:
            for ser in study.RTReferencedSeriesSequence:
                return str(ser.SeriesInstanceUID)
    raise ValueError(f"{rt_path}: no referenced series")


def extract_patient(pid: str) -> tuple[dict, dict]:
    """Rasterize GTV_Mass on the referenced MR series; extract features."""
    import pydicom
    from skimage.draw import polygon as draw_polygon

    files = sorted((CACHE / "mr" / pid).glob("*.dcm"))
    slices = [pydicom.dcmread(str(f)) for f in files]
    d0 = slices[0]
    orient = np.array(d0.ImageOrientationPatient, float)
    row_dir, col_dir = orient[:3], orient[3:]
    normal = np.cross(row_dir, col_dir)
    slices.sort(key=lambda d: float(np.dot(np.array(d.ImagePositionPatient, float), normal)))

    sop = {str(d.SOPInstanceUID): i for i, d in enumerate(slices)}
    rt = pydicom.dcmread(str(CACHE / "rt" / f"{pid}.dcm"))
    names = {int(x.ROINumber): str(x.ROIName) for x in rt.StructureSetROISequence}
    mask = np.zeros((int(d0.Rows), int(d0.Columns), len(slices)), bool)
    n_contours = 0
    for rc in rt.ROIContourSequence:
        if names.get(int(rc.ReferencedROINumber)) != "GTV_Mass":
            continue
        for contour in getattr(rc, "ContourSequence", []):
            uid = str(contour.ContourImageSequence[0].ReferencedSOPInstanceUID)
            if uid not in sop:
                continue
            z = sop[uid]
            d = slices[z]
            ipp = np.array(d.ImagePositionPatient, float)
            ps = np.array(d.PixelSpacing, float)  # row, col mm
            pts = np.array(contour.ContourData, float).reshape(-1, 3) - ipp
            # patient coords -> (col, row) via orientation basis
            col = (pts @ row_dir) / ps[1]
            row = (pts @ col_dir) / ps[0]
            rr, cc = draw_polygon(row, col, shape=(int(d0.Rows), int(d0.Columns)))
            mask[rr, cc, z] = True
            n_contours += 1
    if n_contours == 0 or mask.sum() == 0:
        raise ValueError(f"{pid}: GTV_Mass rasterization empty ({n_contours} contours)")

    vol = np.stack(
        [
            d.pixel_array.astype(np.float32) * float(getattr(d, "RescaleSlope", 1))
            + float(getattr(d, "RescaleIntercept", 0))
            for d in slices
        ],
        axis=-1,
    )
    positions = np.array(
        [float(np.dot(np.array(d.ImagePositionPatient, float), normal)) for d in slices]
    )
    dz = float(np.median(np.abs(np.diff(positions)))) if len(slices) > 1 else 1.0
    ps = [float(x) for x in d0.PixelSpacing]
    feats = mask_features(robust_zscore(vol), mask, (ps[0], ps[1], dz))
    meta = {
        "n_slices": len(slices),
        "n_contours": n_contours,
        "mask_voxels": int(mask.sum()),
        "spacing_mm": [ps[0], ps[1], dz],
    }
    return feats, meta


def load_clinical() -> dict[str, dict]:
    import openpyxl

    wb = openpyxl.load_workbook(CACHE / "clinical.xlsx", data_only=True)
    ws = wb["Clinical Information"]
    rows = list(ws.iter_rows(values_only=True))
    header = [str(h) for h in rows[0]]
    clinical: dict[str, dict] = {}
    for row in rows[1:]:
        rec = dict(zip(header, row, strict=True))
        pid = rec.get("Patient ID")
        if not (isinstance(pid, str) and pid.startswith("STS_")):
            continue
        grade = rec.get("Grade")
        site = str(rec.get("Site of primary STS") or "")
        clinical[pid] = {
            "age": float(rec["Age"]) if rec.get("Age") is not None else np.nan,
            "sex_male": 1.0 if rec.get("Sex") == "Male" else 0.0,
            "grade_high": (
                1.0 if grade == "High" else 0.0 if grade in ("Low", "Intermediate") else np.nan
            ),
            "site_thigh": 1.0 if "thigh" in site else 0.0,
            "grade_raw": grade,
            "site_raw": site,
            "mskc_type": rec.get("MSKCC type"),
        }
    ws = wb["Outcome vector"]
    for row in list(ws.iter_rows(values_only=True))[1:]:
        if isinstance(row[0], str) and row[0] in clinical:
            clinical[row[0]]["lung_mets"] = int(row[1])
    return clinical


def bootstrap_auc_ci(
    y: np.ndarray, pred: np.ndarray, rng: np.random.Generator
) -> tuple[float, float]:
    aucs = []
    n = len(y)
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        aucs.append(auc_score(y[idx], pred[idx]))
    return float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))


def evaluate_model(
    x: np.ndarray, y: np.ndarray, rng: np.random.Generator
) -> dict:
    loo_pred = oof_predictions(x, y, LAMBDA_HEADLINE, loo_folds(len(y)))
    loo_auc = auc_score(y, loo_pred)
    ci = bootstrap_auc_ci(y, loo_pred, rng)
    grid = {
        str(lam): auc_score(y, oof_predictions(x, y, lam, loo_folds(len(y))))
        for lam in LAMBDA_GRID
    }
    repeat_aucs = []
    for _ in range(N_REPEATS_5FOLD):
        folds = stratified_folds(y, 5, rng)
        repeat_aucs.append(auc_score(y, oof_predictions(x, y, LAMBDA_HEADLINE, folds)))
    return {
        "lambda_headline": LAMBDA_HEADLINE,
        "loo_auc": loo_auc,
        "loo_auc_bootstrap_ci95": list(ci),
        "loo_auc_by_lambda": grid,
        "repeated_5fold_auc_median": float(np.median(repeat_aucs)),
        "repeated_5fold_auc_iqr": [
            float(np.percentile(repeat_aucs, 25)),
            float(np.percentile(repeat_aucs, 75)),
        ],
        "loo_predictions": [float(p) for p in loo_pred],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()
    if not args.skip_download:
        ensure_data()

    clinical = load_clinical()
    pids = sorted(clinical)
    assert len(pids) == 51, f"expected 51 patients, got {len(pids)}"
    y = np.array([clinical[p]["lung_mets"] for p in pids])
    print(f"n={len(pids)} lung_mets={int(y.sum())}", flush=True)

    imaging_rows, metas = [], {}
    for pid in pids:
        feats, meta = extract_patient(pid)
        imaging_rows.append(feats)
        metas[pid] = meta
        print(pid, "vol_cm3", round(feats["shape_volume_cm3"], 1), flush=True)
    imaging_names = sorted(imaging_rows[0])
    x_img = np.array([[r[k] for k in imaging_names] for r in imaging_rows], dtype=float)
    clinical_names = ["age", "sex_male", "grade_high", "site_thigh"]
    x_clin = np.array([[clinical[p][k] for k in clinical_names] for p in pids], dtype=float)

    rng = np.random.default_rng(SEED)
    models = {
        "clinical_only": evaluate_model(x_clin, y, rng),
        "imaging_only": evaluate_model(x_img, y, rng),
        "clinical_plus_imaging": evaluate_model(np.hstack([x_clin, x_img]), y, rng),
    }
    for name, m in models.items():
        print(name, "LOO AUC", round(m["loo_auc"], 3),
              "CI", [round(v, 3) for v in m["loo_auc_bootstrap_ci95"]],
              "5fold med", round(m["repeated_5fold_auc_median"], 3), flush=True)

    # Paired bootstrap for combined - clinical delta on LOO predictions.
    pred_c = np.array(models["clinical_only"]["loo_predictions"])
    pred_ci = np.array(models["clinical_plus_imaging"]["loo_predictions"])
    deltas = []
    for _ in range(N_BOOTSTRAP):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        deltas.append(auc_score(y[idx], pred_ci[idx]) - auc_score(y[idx], pred_c[idx]))
    delta = {
        "loo_auc_delta_combined_minus_clinical": float(
            models["clinical_plus_imaging"]["loo_auc"] - models["clinical_only"]["loo_auc"]
        ),
        "bootstrap_ci95": [
            float(np.percentile(deltas, 2.5)),
            float(np.percentile(deltas, 97.5)),
        ],
    }

    vol = x_img[:, imaging_names.index("shape_volume_cm3")]
    # Post-hoc sensitivity (labeled as such): the univariate volume signal
    # below motivated checking clinical + log-volume alone, since the full
    # 46-feature set may dilute a size-concentrated signal at n=51.
    x_clin_vol = np.hstack([x_clin, np.log10(vol).reshape(-1, 1)])
    models["clinical_plus_log_volume_posthoc"] = evaluate_model(x_clin_vol, y, rng)
    m = models["clinical_plus_log_volume_posthoc"]
    print("clinical_plus_log_volume_posthoc", "LOO AUC", round(m["loo_auc"], 3),
          "CI", [round(v, 3) for v in m["loo_auc_bootstrap_ci95"]],
          "5fold med", round(m["repeated_5fold_auc_median"], 3), flush=True)
    results = {
        "dataset": {
            "collection": "TCIA Soft-tissue-Sarcoma",
            "doi": "10.7937/K9/TCIA.2015.7GO2GSKS",
            "license": "CC BY 3.0",
            "access": "public download via NBIA API, no registration (verified 2026-12-25)",
            "n_patients": len(pids),
            "endpoint": "lung metastasis development during follow-up (binary)",
            "n_events": int(y.sum()),
            "imaging": "T2 fat-suppressed MRI (26) or STIR MRI (25), GTV_Mass RTSTRUCT contours; "
                       "GTV_Edema excluded; PET/CT not used",
            "reference": "Vallieres et al., Phys Med Biol 2015;60:5471-5496 "
                         "(joint FDG-PET + MRI texture model)",
        },
        "method": {
            "features": f"{len(imaging_names)} analogous shape/first-order/GLCM features; "
                        "MRI robust z-score (median/MAD over nonzero voxels) before "
                        "first-order/GLCM; z-score fraction bands replace HU bands",
            "clinical_features": clinical_names,
            "model": "ridge-penalized logistic regression, pre-specified lambda, "
                     "no feature selection, preprocessing refit inside every fold",
            "validation": "leave-one-out CV (headline) + 200x repeated stratified 5-fold; "
                          "bootstrap CI over patients on LOO predictions",
            "locked_nsclc_score_transport": "not attempted: NSCLC intensity features are "
                "CT Hounsfield-unit based, its clinical inputs (T/N/M stage) do not exist "
                "here, and it predicts overall survival rather than lung metastasis",
        },
        "models": models,
        "delta": delta,
        "univariate_tumor_volume_auc": auc_score(y, vol),
        "median_tumor_volume_cm3_by_outcome": {
            "lung_mets": float(np.median(vol[y == 1])),
            "no_lung_mets": float(np.median(vol[y == 0])),
        },
        "imaging_feature_names": imaging_names,
        "patient_ids": pids,
        "extraction_meta": metas,
        "limitations": [
            "n=51 with 19 events: AUC confidence intervals are wide and model ranking is unstable",
            "T2FS and STIR are pooled as one fat-suppressed T2-like sequence (as in the "
            "source study); scanner/protocol heterogeneity is not harmonized beyond z-scoring",
            "binary lung-metastasis endpoint ignores follow-up duration and competing events",
            "single-center retrospective cohort from 2004-2011; no external validation",
            "bootstrap CI is conditional on the LOO predictions, not a full refit bootstrap",
        ],
    }
    dest = REPO / "results" / "sarcoma_cross_cancer_evaluation.json"
    dest.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
