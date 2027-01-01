"""Ridge-Cox risk scoring from the exported model JSON.

Models were trained on the full TCIA NSCLC-Radiomics cohort (n=422,
373 events). Historical fold-mean C-index: clinical-only 0.554,
clinical+imaging 0.608 (cv_c_index_reference values are fold means).
Pooled OOF values in the later volume-centered protocol are clinical
0.5496 and clinical+radiomics 0.6064; radiomics beyond clinical +
log-volume is not established. See results/modeling_results.json and
results/volume_centered_summary.md.

Input-integrity contract (Patch B, plan items 25-26):

* Missing/unparseable values follow the frozen training preprocessor
  only: median-impute, then clip to the training 1/99% range, then
  standardize. Every imputed/clipped feature is reported by name and
  count per model -- imputation is never silent.
* Missing M stage is missing (NaN -> median-imputed and flagged), not
  M0. (Previously missing/unparseable M silently became 0.0, so scores
  for M-missing patients change; complete-input scores are unchanged.)
* Present-but-invalid clinical values are rejected, not imputed/clipped
  into plausibility: age must be in (0, 120] years, T an integer 0-4,
  N an integer 0-3, M an integer 0-1. Unit-suspect values (age 840
  months, age 9999) therefore error instead of scoring.
* ``_num`` rejects booleans and non-finite values (``inf``/``nan`` in
  any spelling) as missing. Deliberately unparsed forms -- ``"T2"``,
  ``"70 years"``, gender ``"M"`` -- are likewise missing-and-flagged,
  never silently coerced.
* Entirely missing input is rejected: all five clinical values missing,
  or no finite imaging feature at all, raises ``ValueError`` instead of
  returning a median-patient score dressed as a patient score.

Orientation contract: the grid-based imaging features were trained on
identity in-plane orientation (ImageOrientationPatient
``[1,0,0, 0,1,0]``). Orientation-aware extraction of a non-identity
acquisition is preserved for research/QC, but feature compatibility
with the training definitions is not established, so the DICOM-to-Cox
scoring pathway (``OncologyTools.cox_risk_score``) rejects it via
``orientation_scoring_rejection`` until that compatibility is shown.
The criterion is the in-plane IOP triplets only. A descending slice
stack with identity IOP -- the cohort's one documented direction
anomaly, LUNG1-246 diag(1,1,-1) in SimpleITK direction terms, i.e.
identity in-plane axes with slice order flipped -- is in-plane
identity, keeps the historical ascending-z slice ordering, and scores
as before. A flipped in-plane axis (e.g. IOP ``[-1,0,0, 0,1,0]``,
slice normal -z) is non-identity and is rejected. ``CoxScorer.score``
itself scores a feature dict (e.g. training-table features) and has
no DICOM provenance; DICOM-derived features must reach it through
the gated tool pathway.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

CLINICAL_FEATURES = ("age", "T_stage", "N_stage", "M_stage_binary", "gender_male")


def _num(value: object) -> float:
    """Parse a finite float; NaN for missing/unparseable/non-finite.

    Booleans are not numbers here (``True`` must not become T stage 1),
    and ``inf``/``nan`` -- numeric or string -- are missing, not values
    to be clipped into the training range.
    """
    if isinstance(value, bool) or value is None:
        return float("nan")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return float("nan")
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return parsed if math.isfinite(parsed) else float("nan")


def _validate_clinical_range(name: str, value: float, lo: float, hi: float,
                             *, integer: bool = False,
                             lo_exclusive: bool = False) -> float:
    """Reject a present-but-implausible clinical value; pass NaN through.

    Missing (NaN) is handled by the frozen imputation contract and
    flagged in the score output. A present value outside its clinical
    range is a data error (wrong unit, wrong column, corrupt row) and
    must not be clipped into a plausible-looking score.
    """
    if value != value:  # missing: imputed + flagged downstream
        return value
    below = value <= lo if lo_exclusive else value < lo
    if below or value > hi or (integer and value != int(value)):
        kind = "integer " if integer else ""
        bound = f"({lo:g}, {hi:g}]" if lo_exclusive else f"[{lo:g}, {hi:g}]"
        raise ValueError(f"clinical {name}={value:g} outside valid {kind}range {bound}")
    return value


def clinical_values(clinical: dict) -> dict[str, float]:
    """Feature construction must match the training pipeline.

    Raises ``ValueError`` for present-but-out-of-range age/T/N/M.
    Missing M is NaN (median-imputed + flagged by the scorer), not M0.
    """
    if not isinstance(clinical, dict):
        raise ValueError("clinical must be a dict")
    age = _validate_clinical_range(
        "age", _num(clinical.get("age")), 0, 120, lo_exclusive=True)
    t_stage = _validate_clinical_range(
        "T_stage", _num(clinical.get("clinical.T.Stage")), 0, 4, integer=True)
    n_stage = _validate_clinical_range(
        "N_stage", _num(clinical.get("Clinical.N.Stage")), 0, 3, integer=True)
    m_stage = _validate_clinical_range(
        "M_stage", _num(clinical.get("Clinical.M.Stage")), 0, 1, integer=True)
    gender = str(clinical.get("gender", "")).strip().lower()
    return {
        "age": age,
        "T_stage": t_stage,
        "N_stage": n_stage,
        "M_stage_binary": float("nan") if m_stage != m_stage else float(m_stage > 0),
        "gender_male": 1.0 if gender == "male" else (0.0 if gender == "female" else float("nan")),
    }


def orientation_scoring_rejection(
        dicom_meta: object) -> tuple[str, str] | None:
    """(error_code, message) if DICOM-derived features must not be scored.

    ``None`` only when extraction metadata proves in-plane identity
    orientation (``geometry.inplane_identity_orientation is True``).
    Explicit non-identity is rejected because compatibility of the
    orientation-aware features with the identity-trained Cox models
    is not established; missing/malformed provenance is likewise
    rejected -- unproven orientation is not identity orientation.
    Slice-stack order alone never triggers this: identity IOP with a
    descending stack (the LUNG1-246 diag(1,1,-1) slice-order anomaly)
    carries the identity flag and scores as historically.
    """
    geometry = dicom_meta.get("geometry") if isinstance(dicom_meta, dict) else None
    flag = (geometry.get("inplane_identity_orientation")
            if isinstance(geometry, dict) else None)
    if flag is True:
        return None
    if flag is False:
        return (
            "nonidentity_orientation_scoring_rejected",
            "non-identity in-plane DICOM orientation: Cox scoring "
            "rejected because compatibility of orientation-aware "
            "features with the identity-orientation training cohort "
            "is not established; extracted features remain available "
            "for research/QC, but no risk score is produced")
    return (
        "orientation_not_established",
        "DICOM in-plane orientation not established from extraction "
        "metadata: Cox scoring rejected; call "
        "extract_features_from_dicom first so orientation is validated")


def percentile_of(sorted_values: list[float], value: float) -> float:
    """Percentile (0-100) of value within sorted_values.

    NaN if the reference is empty, the value is non-finite, or any
    reference value is non-finite: a missing feature has no percentile,
    it is not "lowest in cohort" (0.0).
    """
    if not sorted_values or not math.isfinite(value):
        return float("nan")
    if any(not math.isfinite(x) for x in sorted_values):
        return float("nan")
    return 100.0 * sum(1 for x in sorted_values if x <= value) / len(sorted_values)


class CoxScorer:
    """Scores patients with the locked ridge-Cox models in a model JSON."""

    def __init__(self, models_json: str | Path):
        self.payload = json.loads(Path(models_json).read_text(encoding="utf-8"))

    def score(self, clinical: dict, features: dict) -> dict:
        """Risk score, cohort percentile, and HR vs cohort median per model.

        Missing values are median-imputed and all inputs are clipped to
        the training 1/99% range before standardization, matching the
        training preprocessor; each model's result reports
        ``n_imputed``/``imputed_features`` and
        ``n_clipped``/``clipped_features`` so consumers must disclose
        them. Also returns imaging_percentile_shift.

        Raises ``ValueError`` when a present clinical value is out of
        range, when all clinical values are missing, or when no finite
        imaging feature is provided at all.
        """
        if not isinstance(features, dict):
            raise ValueError("features must be a dict")
        clin = clinical_values(clinical)
        if all(clin[name] != clin[name] for name in CLINICAL_FEATURES):
            raise ValueError("all clinical values missing/invalid; refusing to score")
        combined = self.payload["models"]["clinical_plus_imaging"]["features"]
        imaging_names = [f for f in combined if f not in clin]
        if not any(_num(features.get(f)) == _num(features.get(f)) for f in imaging_names):
            raise ValueError(
                "no finite imaging features provided; refusing to score "
                "the clinical+imaging model on imputed imaging alone")
        results = {}
        for name, model in self.payload["models"].items():
            prep = model["preprocessor"]
            score = 0.0
            imputed: list[str] = []
            clipped_names: list[str] = []
            for i, feat in enumerate(model["features"]):
                raw = clin[feat] if feat in clin else _num(features.get(feat))
                if raw != raw:  # NaN -> training median impute, flagged
                    imputed.append(feat)
                    raw = prep["median"][i]
                clipped = min(max(raw, prep["clip_lo_1pct"][i]), prep["clip_hi_99pct"][i])
                if clipped != raw:
                    clipped_names.append(feat)
                z = (clipped - prep["mean"][i]) / prep["sd"][i]
                score += z * model["beta"][i]
            cohort = sorted(model["cohort_risk_scores"])
            results[name] = {
                "risk_score": round(score, 4),
                "cohort_percentile": round(percentile_of(cohort, score), 1),
                "hazard_ratio_vs_median": round(
                    math.exp(score - model["cohort_risk_median"]), 3
                ),
                "cv_c_index": self.payload["cv_c_index_reference"].get(name),
                "n_features": len(model["features"]),
                "n_imputed": len(imputed),
                "imputed_features": imputed,
                "n_clipped": len(clipped_names),
                "clipped_features": clipped_names,
            }
        c = results["clinical"]["cohort_percentile"]
        ci = results["clinical_plus_imaging"]["cohort_percentile"]
        results["imaging_percentile_shift"] = round(ci - c, 1)
        return results
