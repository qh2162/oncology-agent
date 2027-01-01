"""Ridge-Cox risk scoring from the exported model JSON.

Models were trained on the full TCIA NSCLC-Radiomics cohort (n=422,
373 events). Historical fold-mean C-index: clinical-only 0.554,
clinical+imaging 0.608 (cv_c_index_reference values are fold means).
Pooled OOF values in the later volume-centered protocol are clinical
0.5496 and clinical+radiomics 0.6064; radiomics beyond clinical +
log-volume is not established. See results/modeling_results.json and
results/volume_centered_summary.md.

Input-integrity contract (Patch B, plan items 25-26; tightened by
Patches F/F2):

* Legitimately missing values -- an absent key, ``None``, an empty or
  whitespace-only string, or a numeric NaN sentinel -- follow the
  frozen training preprocessor only: median-impute, then clip to the
  training 1/99% range, then standardize. Every imputed/clipped
  feature is reported by name and count per model -- imputation is
  never silent.
* Invalid-present values are a different thing from missing and are
  rejected, never collapsed to missing and imputed: a non-empty
  unparseable string (``"70 years"``, ``"T2"``, ``"nan"``), a
  non-finite number or spelling (``inf``/``-Infinity``, numeric or
  string), a boolean (``True`` must not become T stage 1), or a
  gender other than male/female (``"unknown"``, ``"M"``) raises
  ``ValueError`` naming the field. Deliberately unparsed forms are
  errors, not missing-and-flagged, and are never silently coerced.
* Present-but-out-of-range clinical values are likewise rejected, not
  imputed/clipped into plausibility: age must be in (0, 120] years,
  T an integer 0-4, N an integer 0-3, M an integer 0-1. Unit-suspect
  values (age 840 months, age 9999) therefore error instead of
  scoring.
* Missing M stage is missing, not M0. Since Patch F2 it is not scored
  at all (below); the completeness error still names it explicitly
  as missing (not M0), because the training median for
  ``M_stage_binary`` is 0.0 and an imputed M would be numerically
  identical to observed M0.
* Entirely missing input is rejected instead of returning a
  median-patient score dressed as a patient score.

Orientation contract: the grid-based imaging features were trained on
identity in-plane orientation (ImageOrientationPatient
``[1,0,0, 0,1,0]``). Orientation-aware extraction of a non-identity
acquisition is preserved for research/QC, but feature compatibility
with the training definitions is not established, so the DICOM-to-Cox
scoring pathway (``OncologyTools.cox_risk_score``) rejects it via
``orientation_scoring_rejection`` until that compatibility is shown.
The criterion is the in-plane IOP triplets only. A descending slice
stack with identity IOP (diag(1,1,-1) in SimpleITK direction terms,
i.e. identity in-plane axes with slice order flipped) is in-plane
identity and keeps the historical ascending-z slice ordering; stack
order alone does not trigger this rejection. That is not a claim
about every historical case: measured extraction coverage of the
historical 422-participant research cohort is 421/422 accepted, the
one rejected case failing conservative duplicate-slice-position
validation (no special-case exception) before scoring. Among the
421 accepted cases, masks are voxel-identical to the historical
reconstruction (Dice 1.0, voxel counts exact) and Cox scores agree
to four decimal places (clinical delta 0, combined maximum delta
1.93e-8); 4 accepted cases carry slice-gap flags (28 gaps total).
A flipped in-plane axis (e.g. IOP ``[-1,0,0, 0,1,0]``,
slice normal -z) is non-identity and is rejected. ``CoxScorer.score``
itself scores a feature dict (e.g. training-table features) and has
no DICOM provenance; DICOM-derived features must reach it through
the gated tool pathway.

Completeness contract (Patch F, tightened by Patch F2): imputation is
supported only for the missingness the training data actually
exhibit, not for arbitrary sparse input. Evidence in this repo:
training clinical missingness (n=422, ``results/modeling_results.json``)
is age 22 (5.2%), T 1 (0.24%), N/M/gender 0; the 10 shipped cohort
feature distributions (including two GLCM features) are finite for
all 422 patients; the external locked validation needed no
imputation at all. No per-patient joint missingness pattern and no
imaging missingness counts are shipped -- in particular there is no
evidence age and T were ever jointly missing, and none that any
imaging feature (including a whole GLCM block, the extractor's
tiny-mask mechanism) was missing in training. The scoreable patterns
are therefore exactly:

* complete input (0 of 51 combined-model features imputed);
* age-only missing (1 of 51 imputed);
* T-stage-only missing (1 of 51 imputed).

Everything else is rejected with the offending pattern named:
N/M/gender missing (never missing in training), joint age+T missing
(no joint-pattern evidence), and any imaging missing -- shape,
first-order, GLCM partial or whole-block alike. Patch F additionally
admitted up to 2 clinical missing and a whole GLCM block (14/51);
F2 withdraws both as unevidenced. Complete-input scores are
bit-identical to Patch F; age-only/T-only scores are unchanged too.
The deterministic disclosure naming every imputed/clipped feature
and the explicit M-stage status is preserved in every output.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

CLINICAL_FEATURES = ("age", "T_stage", "N_stage", "M_stage_binary", "gender_male")
STAGE_FEATURES = ("T_stage", "N_stage", "M_stage_binary")
# Patch F2 completeness contract (see module docstring). The only
# scoreable missingness patterns, as tuples of imputed clinical
# features in CLINICAL_FEATURES order; imaging caps are all zero, so
# at most 1 of the 51 combined-model features is ever imputed.
SCOREABLE_MISSING_PATTERNS = ((), ("age",), ("T_stage",))
MAX_CLINICAL_IMPUTED = 1
MAX_STAGE_IMPUTED = 1
MAX_COMBINED_IMPUTED = 1
IMAGING_GROUP_CAPS = {"shape": 0, "first_order": 0, "glcm": 0, "other": 0}


def _feature_group(name: str) -> str:
    if name in CLINICAL_FEATURES:
        return "clinical"
    if name.startswith("shape_"):
        return "shape"
    if name.startswith("fo_"):
        return "first_order"
    if name.startswith("glcm_"):
        return "glcm"
    return "other"


def _is_missing(value: float) -> bool:
    return value != value  # NaN


def m_stage_status(clin: dict, imputed_input: float) -> dict:
    """Observed M0/M1 vs missing-M, explicitly distinguished.

    Missing M is no longer scored (Patch F2), but completeness errors
    and legacy scorer dicts still carry this status: the training
    median for ``M_stage_binary`` is 0.0, numerically the M0 input,
    so ``status``/``note`` are the only honest distinction and must
    never let a missing M be reported as M0.
    """
    value = clin["M_stage_binary"]
    if _is_missing(value):
        return {
            "status": "missing_imputed",
            "observed_value": None,
            "model_input_M_stage_binary": imputed_input,
            "model_input_is_imputed": True,
            "note": ("M stage missing (not M0): training-median "
                     "imputation would use model input "
                     f"M_stage_binary={imputed_input:g}, numerically "
                     "identical to observed M0; do not report as M0"),
        }
    observed = int(value)
    return {
        "status": f"observed_M{observed}",
        "observed_value": observed,
        "model_input_M_stage_binary": float(observed),
        "model_input_is_imputed": False,
        "note": f"M stage observed as M{observed}; model input "
                f"M_stage_binary={observed:g} is measured, not imputed",
    }


def _invalid_present(name: str, kind: str) -> ValueError:
    # The raw value is deliberately not echoed: it is untrusted input
    # (free text from a clinical table) and the field + kind are what
    # the caller needs to fix the record.
    return ValueError(
        f"invalid present value for {name} ({kind}); refusing to "
        "treat it as missing or impute it -- supply a valid value or "
        "leave the field empty if it is genuinely missing")


def _num(value: object, name: str = "value") -> float:
    """Parse a finite float; NaN only for legitimately missing input.

    Legitimately missing is exactly: ``None`` (including an absent
    key), an empty/whitespace-only string, or a numeric NaN sentinel
    (the feature extractor's missing marker). Anything else present
    but not a finite number -- ``"70 years"``, ``"T2"``, ``"nan"``,
    ``inf`` in any spelling, a boolean, a list -- is invalid-present
    and raises ``ValueError``; it is never collapsed to missing and
    median-imputed (Patch F2).
    """
    if value is None:
        return float("nan")
    if isinstance(value, bool):
        raise _invalid_present(name, "boolean is not a number")
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return float("nan")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError):
        kind = ("non-numeric string" if isinstance(value, str)
                else f"unsupported type {type(value).__name__}")
        raise _invalid_present(name, kind) from None
    if math.isnan(parsed):
        if isinstance(value, str):
            # A present "nan" token is not an empty field.
            raise _invalid_present(name, "non-numeric string")
        return float("nan")  # numeric NaN sentinel: legitimately missing
    if not math.isfinite(parsed):
        raise _invalid_present(name, "non-finite number")
    return parsed


def _validate_clinical_range(name: str, value: float, lo: float, hi: float,
                             *, integer: bool = False,
                             lo_exclusive: bool = False) -> float:
    """Reject a present-but-implausible clinical value; pass NaN through.

    Missing (NaN) is handled by the completeness contract and, when
    scoreable, flagged in the score output. A present value outside
    its clinical range is a data error (wrong unit, wrong column,
    corrupt row) and must not be clipped into a plausible score.
    """
    if value != value:  # legitimately missing
        return value
    below = value <= lo if lo_exclusive else value < lo
    if below or value > hi or (integer and value != int(value)):
        kind = "integer " if integer else ""
        bound = f"({lo:g}, {hi:g}]" if lo_exclusive else f"[{lo:g}, {hi:g}]"
        raise ValueError(f"clinical {name}={value:g} outside valid {kind}range {bound}")
    return value


def clinical_values(clinical: dict) -> dict[str, float]:
    """Feature construction must match the training pipeline.

    Raises ``ValueError`` for invalid-present values (unparseable,
    non-finite, boolean, gender other than male/female) and for
    present-but-out-of-range age/T/N/M. Legitimately missing fields
    (absent/``None``/empty/numeric NaN) encode as NaN -- including
    missing M, which is NaN, not M0; whether a missing pattern may
    be scored is the scorer's completeness contract, not decided
    here.
    """
    if not isinstance(clinical, dict):
        raise ValueError("clinical must be a dict")
    age = _validate_clinical_range(
        "age", _num(clinical.get("age"), "age"), 0, 120, lo_exclusive=True)
    t_stage = _validate_clinical_range(
        "T_stage", _num(clinical.get("clinical.T.Stage"), "T_stage"),
        0, 4, integer=True)
    n_stage = _validate_clinical_range(
        "N_stage", _num(clinical.get("Clinical.N.Stage"), "N_stage"),
        0, 3, integer=True)
    m_stage = _validate_clinical_range(
        "M_stage", _num(clinical.get("Clinical.M.Stage"), "M_stage"),
        0, 1, integer=True)
    raw_gender = clinical.get("gender")
    if raw_gender is None or (isinstance(raw_gender, float)
                              and math.isnan(raw_gender)) or \
            (isinstance(raw_gender, str) and not raw_gender.strip()):
        gender_male = float("nan")  # legitimately missing
    elif isinstance(raw_gender, str) and \
            raw_gender.strip().lower() in ("male", "female"):
        gender_male = 1.0 if raw_gender.strip().lower() == "male" else 0.0
    else:
        raise _invalid_present(
            "gender", "expected 'male' or 'female'")
    return {
        "age": age,
        "T_stage": t_stage,
        "N_stage": n_stage,
        "M_stage_binary": float("nan") if m_stage != m_stage else float(m_stage > 0),
        "gender_male": gender_male,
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
    descending stack (diag(1,1,-1) slice order) carries the identity
    flag. Duplicate slice positions are a separate extraction-time
    rejection: of the historical 422-participant cohort, 421 cases
    are accepted for extraction and one is rejected on that
    conservative rule, with no special-case exception.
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

    def _completeness(self, clin: dict, features: dict) -> dict:
        """Imputed-feature pattern by group + contract violations.

        Imaging values pass through ``_num``: legitimately missing
        (absent/``None``/empty/numeric NaN) counts toward the pattern;
        invalid-present (``inf``, boolean, unparseable) raises
        ``ValueError`` instead of being counted as missing.
        """
        combined = self.payload["models"]["clinical_plus_imaging"]["features"]
        groups: dict[str, dict] = {}
        for feat in combined:
            raw = clin[feat] if feat in clin else _num(features.get(feat), feat)
            group = groups.setdefault(
                _feature_group(feat),
                {"n_features": 0, "imputed_features": []})
            group["n_features"] += 1
            if _is_missing(raw):
                group["imputed_features"].append(feat)
        for group in groups.values():
            group["n_imputed"] = len(group["imputed_features"])
            group["n_observed"] = group["n_features"] - group["n_imputed"]
        clinical_imputed = groups["clinical"]["imputed_features"]
        stage_imputed = [f for f in clinical_imputed if f in STAGE_FEATURES]
        violations = []
        if len(clinical_imputed) == len(CLINICAL_FEATURES):
            violations.append(
                "all clinical values missing "
                f"({', '.join(clinical_imputed)})")
        elif tuple(clinical_imputed) not in SCOREABLE_MISSING_PATTERNS:
            violations.append(
                "clinical missing pattern "
                f"({', '.join(clinical_imputed)}) is not scoreable; "
                "only complete, age-only, or T-stage-only missingness "
                "is supported (N/M/gender missing and joint age+T "
                "missing are rejected)")
        if len(clinical_imputed) > MAX_CLINICAL_IMPUTED:
            violations.append(
                f"clinical imputed {len(clinical_imputed)}/"
                f"{len(CLINICAL_FEATURES)} exceeds cap "
                f"{MAX_CLINICAL_IMPUTED} ({', '.join(clinical_imputed)})")
        if len(stage_imputed) > MAX_STAGE_IMPUTED:
            violations.append(
                f"stage imputed {len(stage_imputed)}/{len(STAGE_FEATURES)} "
                f"exceeds cap {MAX_STAGE_IMPUTED} "
                f"({', '.join(stage_imputed)})")
        imaging_observed = sum(
            g["n_observed"] for name, g in groups.items()
            if name != "clinical")
        if imaging_observed == 0:
            violations.append(
                "no finite imaging features provided; refusing to score "
                "the clinical+imaging model on imputed imaging alone")
        for name in ("shape", "first_order", "glcm", "other"):
            group = groups.get(name)
            if group and group["n_imputed"] > IMAGING_GROUP_CAPS[name]:
                violations.append(
                    f"{name} imputed {group['n_imputed']}/"
                    f"{group['n_features']} exceeds cap "
                    f"{IMAGING_GROUP_CAPS[name]} "
                    f"({', '.join(group['imputed_features'])})")
        return {"groups": groups, "violations": violations}

    def score(self, clinical: dict, features: dict) -> dict:
        """Risk score, cohort percentile, and HR vs cohort median per model.

        Only complete, age-only-missing, or T-stage-only-missing
        input scores (Patch F2 completeness contract, module
        docstring): at most 1 of 51 combined-model features is
        median-imputed, then all inputs are clipped to the training
        1/99% range before standardization, matching the training
        preprocessor. Unsupported missingness patterns and
        invalid-present values raise ``ValueError`` naming the
        pattern/field. Every result carries per-model
        ``n_imputed``/``imputed_features`` and
        ``n_clipped``/``clipped_features``, an ``input_quality`` block
        (per-group completeness, explicit ``m_stage`` status, and a
        deterministic ``disclosure`` sentence naming every imputed and
        clipped feature) so no consumer can present the score without
        the disclosure being available verbatim.
        """
        if not isinstance(features, dict):
            raise ValueError("features must be a dict")
        clin = clinical_values(clinical)
        completeness = self._completeness(clin, features)
        clinical_model = self.payload["models"]["clinical"]
        m_index = clinical_model["features"].index("M_stage_binary")
        m_status = m_stage_status(
            clin, clinical_model["preprocessor"]["median"][m_index])
        if completeness["violations"]:
            raise ValueError(
                "unsupported input completeness pattern; refusing to "
                "score: " + "; ".join(completeness["violations"])
                + ". " + m_status["note"] + ".")
        results = {}
        for name, model in self.payload["models"].items():
            prep = model["preprocessor"]
            score = 0.0
            imputed: list[str] = []
            clipped_names: list[str] = []
            for i, feat in enumerate(model["features"]):
                raw = clin[feat] if feat in clin else _num(features.get(feat), feat)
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
                "n_observed": len(model["features"]) - len(imputed),
                "n_imputed": len(imputed),
                "imputed_features": imputed,
                "n_clipped": len(clipped_names),
                "clipped_features": clipped_names,
            }
        c = results["clinical"]["cohort_percentile"]
        ci = results["clinical_plus_imaging"]["cohort_percentile"]
        results["imaging_percentile_shift"] = round(ci - c, 1)
        results["input_quality"] = {
            "completeness_contract": {
                "scoreable_missing_patterns": [
                    list(pattern) for pattern in SCOREABLE_MISSING_PATTERNS],
                "max_combined_imputed": MAX_COMBINED_IMPUTED,
                "max_clinical_imputed": MAX_CLINICAL_IMPUTED,
                "max_stage_imputed": MAX_STAGE_IMPUTED,
                "imaging_group_caps": dict(IMAGING_GROUP_CAPS),
            },
            "groups": completeness["groups"],
            "m_stage": m_status,
            "disclosure": input_quality_disclosure(results, m_status),
        }
        return results


def input_quality_disclosure(models: dict, m_status: dict) -> str:
    """Deterministic disclosure sentence for a scorer result.

    Names every imputed and clipped feature per model (or states the
    counts are zero) and the explicit M-stage status. This exact text
    is what report paths must surface; it is generated in code from
    the scorer flags, never written by the model.
    """
    parts = []
    for name in ("clinical", "clinical_plus_imaging"):
        model = models.get(name, {})
        imputed = model.get("imputed_features", [])
        clipped = model.get("clipped_features", [])
        parts.append(
            f"{name} model: {model.get('n_imputed', 0)} imputed"
            + (f" ({', '.join(imputed)})" if imputed else "")
            + f", {model.get('n_clipped', 0)} clipped to the training "
              "1/99% range"
            + (f" ({', '.join(clipped)})" if clipped else ""))
    return ("; ".join(parts)
            + ". Imputed values are training medians, not measurements. "
            + m_status["note"] + ".")
