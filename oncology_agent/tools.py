"""Agent tools: the operations Gemini can call.

State is per-session and per-patient. Clinical data reaches the model
through an allowlist only (age, gender, histology, T/N/M, overall
stage): outcome variants, identifiers, and free-text columns in the
clinical table are dropped, never returned, and duplicate PatientID
rows are an error (Patch B, plan item 13 / F-6). Tool results are
JSON-serializable dicts (non-finite features are reported as missing,
never as bare NaN/Infinity); errors are
returned as {"error": ...} so the model can recover by calling the
prerequisite tool.

``dispatch`` is the model-facing boundary and enforces, in code rather than
by prompt: an explicit tool allowlist (no attribute lookup by model-supplied
name), exactly one ``patient_id`` argument matching ``LUNG1-<3 digits>``,
and -- when constructed with ``bound_patient_id`` -- that the argument is
the bound patient. Dispatch errors are sanitized: exception text, file
paths, and model-supplied names/values are not echoed back to the model.
Direct method calls remain a trusted in-process API for tests and scripts.

Orientation gating: extraction is orientation-aware and remains
available for research/QC on non-identity in-plane acquisitions, but
``cox_risk_score`` -- the pathway that turns DICOM-derived features
into a risk score -- rejects non-identity in-plane orientation (and
unproven orientation provenance) until feature compatibility with the
identity-orientation training cohort is established. Identity
orientation, including a descending slice stack with identity IOP
(diag(1,1,-1) slice order), passes this gate; duplicate slice
positions are rejected earlier, at extraction. Measured extraction
coverage of the historical 422-participant research cohort is
421/422 accepted (one conservative duplicate-slice rejection, no
special-case exception); among accepted cases masks are
voxel-identical to the historical reconstruction (Dice 1.0, voxel
counts exact) and Cox scores agree to four decimal places
(clinical delta 0, combined maximum delta 1.93e-8).
"""
from __future__ import annotations

import csv
import json
import logging
import math
import re
import statistics
import time

from .config import Paths
from .cox import (
    CoxScorer,
    clinical_values,
    orientation_scoring_rejection,
    percentile_of,
)
from .dicom_features import extract_features
from .segmentation import (
    dice_score,
    load_ct_and_rtstruct_mask,
    mask_volume_cm3,
    seed_from_mask,
    segment_tumor_classical,
)

KEY_FEATURES = [
    ("shape_volume_cm3", "tumor volume (cm3)"),
    ("shape_max_diameter_mm", "max diameter (mm)"),
    ("shape_sphericity_proxy", "sphericity proxy"),
    ("fo_mean", "mean HU"),
    ("fo_std", "HU std"),
    ("fo_entropy", "intensity entropy"),
    ("fo_frac_airlike", "air-like fraction"),
    ("fo_frac_soft", "soft-tissue fraction"),
    ("glcm_contrast_mean", "GLCM contrast"),
    ("glcm_homogeneity_mean", "GLCM homogeneity"),
]

# Clinical allowlist: the only columns that may reach the model, in
# transcript order. Everything else in the table -- survival outcomes
# under any name, PatientName/MRN/other identifiers, free-text notes --
# is dropped at load. PatientID itself is not echoed inside the
# clinical dict; the bound id travels as the top-level patient_id.
CLINICAL_ALLOWLIST = (
    "age",
    "clinical.T.Stage",
    "Clinical.N.Stage",
    "Clinical.M.Stage",
    "Overall.Stage",
    "Histology",
    "gender",
)

# Histology is free text in the source table; only canonical categories
# reach the model, so a crafted value cannot inject instructions or
# numbers that then ground a report. Unrecognized non-empty values
# become "unknown" rather than passing through verbatim.
_HISTOLOGY_CANONICAL = (
    ("adenosquamous", "adenosquamous"),
    ("adenocarcinoma", "adenocarcinoma"),
    ("adeno", "adenocarcinoma"),
    ("squamous", "squamous cell"),
    ("large cell", "large cell"),
    ("large-cell", "large cell"),
    ("small cell", "small cell"),
    ("carcinoid", "carcinoid"),
    ("sarcomatoid", "sarcomatoid"),
    ("not otherwise specified", "nos"),
    ("nos", "nos"),
)
_OVERALL_STAGE_RE = re.compile(r"^(0|I{1,3}|IV)[abc]?$", re.IGNORECASE)


def _canonical_histology(value: object) -> str:
    text = str(value or "").strip().lower()
    if not text:
        return ""
    for needle, canonical in _HISTOLOGY_CANONICAL:
        if needle in text:
            return canonical
    return "unknown"


def _allowlisted_clinical(row: dict) -> dict:
    """Project a raw clinical row onto the allowlist, values sanitized.

    Legitimately missing numeric/gender fields (absent, ``None``,
    empty, numeric NaN) become ``""``. Invalid-present values --
    ``"70 years"``, ``"inf"``, ``"T2"``, gender ``"unknown"``/``"M"``
    -- are not collapsed to ``""`` (Patch F2): they raise
    ``ValueError`` via ``clinical_values`` before anything is
    returned, so an invalid value can neither reach the model as
    free text nor be silently median-imputed downstream as if the
    field were missing. The one translation at this ingestion layer
    is the source clinical table's own missing-value token: an exact
    ``NA`` in a numeric age/T/N/M column (the training table encodes
    its age 22/422 and T 1/422 missingness this way) becomes ``""``,
    legitimately missing, and is then gated/disclosed by the
    completeness contract like any other missing field. No other
    token is translated (``nan``/``N/A``/lowercase variants remain
    invalid-present), and the scorer's direct-dict contract is
    unchanged. Histology/overall stage are not model
    features; they keep their anti-injection canonicalization
    (unrecognized -> ``"unknown"``/``""``).
    """
    clinical = {}
    for column in CLINICAL_ALLOWLIST:
        value = row.get(column)
        if value is None or (isinstance(value, float)
                             and math.isnan(value)):
            raw = ""  # legitimately missing
        else:
            raw = str(value).strip()
        if column == "gender":
            clinical[column] = raw.lower()
        elif column == "Histology":
            clinical[column] = _canonical_histology(raw)
        elif column == "Overall.Stage":
            clinical[column] = raw if _OVERALL_STAGE_RE.match(raw) else ""
        else:  # numeric: age / T / N / M, validated below
            # Source-table missing token (exact "NA" only; see above).
            clinical[column] = "" if raw == "NA" else raw
    # Fail closed on invalid-present / out-of-range values; only a
    # validated dict is ever returned to the model or stored.
    clinical_values(clinical)
    return clinical

# TCIA NSCLC-Radiomics PatientIDs in this cohort look like LUNG1-001.
# Anything else (including prompt-injection text) is rejected before it can
# reach a prompt, a file path, or a tool implementation.
PATIENT_ID_RE = re.compile(r"^LUNG1-\d{3}$")

logger = logging.getLogger(__name__)


def is_valid_patient_id(patient_id: object) -> bool:
    """True iff ``patient_id`` is a string of the form ``LUNG1-<3 digits>``."""
    return isinstance(patient_id, str) and PATIENT_ID_RE.match(patient_id) is not None


def tool_declarations() -> list[dict]:
    """Gemini function declarations for the six agent tools."""
    pid = {"type": "string", "description": "TCIA PatientID, e.g. LUNG1-001"}
    return [
        {
            "name": "load_patient",
            "description": "Load baseline clinical information for a patient "
                           "(age, sex, histology, TNM stage). No survival outcome.",
            "parameters": {"type": "object", "properties": {"patient_id": pid},
                           "required": ["patient_id"]},
        },
        {
            "name": "extract_features_from_dicom",
            "description": "Locate the patient's CT + RTSTRUCT DICOM and extract "
                           "46 radiomics features live (shape, first-order, GLCM).",
            "parameters": {"type": "object", "properties": {"patient_id": pid},
                           "required": ["patient_id"]},
        },
        {
            "name": "cox_risk_score",
            "description": "Score the patient with ridge-Cox models trained on 422 cases: "
                           "clinical-only vs clinical+imaging risk score, cohort "
                           "percentile, hazard ratio vs cohort median. Requires "
                           "load_patient and extract_features_from_dicom first. "
                           "Rejects non-identity in-plane DICOM orientation: "
                           "orientation-aware features are research/QC only "
                           "until compatibility with the identity-orientation "
                           "training cohort is established.",
            "parameters": {"type": "object", "properties": {"patient_id": pid},
                           "required": ["patient_id"]},
        },
        {
            "name": "cohort_percentile",
            "description": "Where this patient's key imaging features sit in the "
                           "422-case cohort (value, percentile, cohort median). "
                           "Requires extract_features_from_dicom first.",
            "parameters": {"type": "object", "properties": {"patient_id": pid},
                           "required": ["patient_id"]},
        },
        {
            "name": "segment_tumor_auto",
            "description": "Optional QC: run the classical seeded geodesic "
                           "segmenter (semi-automatic; single seed point inside "
                           "the tumor, here taken from the RTSTRUCT mask as a "
                           "surrogate clinician click) and compare with the "
                           "provided RTSTRUCT mask (Dice, volumes). Falls back "
                           "to the provided mask if the automatic mask is "
                           "empty or Dice < 0.2. Median Dice 0.65 on a 20-case "
                           "evaluation; not a replacement for the provided "
                           "contour, and radiomics features still come from "
                           "extract_features_from_dicom.",
            "parameters": {"type": "object", "properties": {"patient_id": pid},
                           "required": ["patient_id"]},
        },
        {
            "name": "generate_report",
            "description": "Assemble the structured report scaffold (all computed "
                           "numbers, required sections, caveats). The "
                           "authoritative report is assembled deterministically "
                           "in code; this scaffold only supports optional "
                           "non-authoritative model commentary. Requires "
                           "cox_risk_score first.",
            "parameters": {"type": "object", "properties": {"patient_id": pid},
                           "required": ["patient_id"]},
        },
    ]


def _input_quality_caveat(cox: dict) -> str:
    """Required disclosure of imputed/clipped inputs, from scorer flags.

    The scorer's deterministic disclosure sentence (Patch F) is used
    verbatim when present, so the scaffold, the tool output, and the
    fallback report all carry identical text naming every imputed
    and clipped feature and the explicit M-stage status. The
    reconstruction below only covers scorer dicts built without an
    ``input_quality`` block.
    """
    disclosure = (cox.get("input_quality") or {}).get("disclosure")
    if not disclosure:
        from .cox import input_quality_disclosure, m_stage_status

        imputed = cox.get("clinical", {}).get("imputed_features", [])
        if "M_stage_binary" in imputed:
            m_status = m_stage_status({"M_stage_binary": float("nan")}, 0.0)
        else:  # legacy dict: observed value unknown here, claim neither
            m_status = {"note": "M stage was not imputed"}
        disclosure = input_quality_disclosure(cox, m_status)
    return ("Input quality disclosure (state this in Limitations): "
            + disclosure)


class OncologyTools:
    """Stateful per-patient tool implementations behind the agent."""

    def __init__(self, paths: Paths, bound_patient_id: str | None = None):
        if bound_patient_id is not None and not is_valid_patient_id(bound_patient_id):
            raise ValueError("bound_patient_id must match LUNG1-<3 digits>")
        self.paths = paths
        self.bound_patient_id = bound_patient_id
        self.scorer = CoxScorer(paths.cox_models_json)
        self.distributions = json.loads(
            paths.cohort_distributions_json.read_text(encoding="utf-8")
        )
        self.state: dict[str, dict] = {}
        # Explicit allowlist: only these six operations are reachable through
        # dispatch, whatever name the model supplies. No getattr dispatch, so
        # a future public method is not exposed by accident.
        self._tool_impls = {
            "load_patient": self.load_patient,
            "extract_features_from_dicom": self.extract_features_from_dicom,
            "cox_risk_score": self.cox_risk_score,
            "cohort_percentile": self.cohort_percentile,
            "segment_tumor_auto": self.segment_tumor_auto,
            "generate_report": self.generate_report,
        }

    # -- dispatch ---------------------------------------------------------
    def dispatch(self, name: str, args: dict) -> dict:
        """Call an allowlisted tool; errors return as {"error": ...} dicts.

        Argument shape, patient-id format, and patient binding are checked
        before the implementation runs, and failures are sanitized error
        codes -- no exception text or local paths reach the model.
        """
        fn = self._tool_impls.get(name) if isinstance(name, str) else None
        if fn is None:
            return {"error": "unknown tool", "error_code": "unknown_tool"}
        if not isinstance(args, dict) or set(args) != {"patient_id"}:
            return {"error": "tool arguments must be exactly {patient_id}",
                    "error_code": "invalid_tool_arguments"}
        patient_id = args["patient_id"]
        if not is_valid_patient_id(patient_id):
            return {"error": "patient_id must match LUNG1-<3 digits>",
                    "error_code": "invalid_patient_id"}
        if self.bound_patient_id is not None and patient_id != self.bound_patient_id:
            return {"error": "patient_id does not match the bound patient",
                    "error_code": "patient_mismatch"}
        started = time.time()
        try:
            result = fn(patient_id)
        except Exception:  # details stay in the local log, not the prompt
            logger.exception("tool %s failed", name)
            return {"error": "tool execution failed",
                    "error_code": "tool_execution_failed"}
        if not isinstance(result, dict):
            logger.error("tool %s returned a non-dict result", name)
            return {"error": "tool execution failed",
                    "error_code": "tool_execution_failed"}
        result["_elapsed_seconds"] = round(time.time() - started, 2)
        return result

    def _patient(self, patient_id: str) -> dict:
        return self.state.setdefault(patient_id, {})

    # -- tools ------------------------------------------------------------
    def load_patient(self, patient_id: str) -> dict:
        """Load allowlisted clinical fields; error on duplicate rows.

        Duplicate PatientID rows are ambiguous (training dedup and a
        first-row read can disagree on the same patient), so they fail
        closed instead of silently taking the first. Invalid-present
        values (``"70 years"``, ``"inf"``, gender ``"unknown"``) and
        present-but-out-of-range age/T/N/M likewise raise, via
        ``_allowlisted_clinical``/``clinical_values``; legitimately
        missing fields load as ``""`` and are gated at scoring time.
        """
        matches = []
        with open(self.paths.clinical_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("PatientID") == patient_id:
                    matches.append(row)
        if not matches:
            return {"error": f"patient {patient_id} not in clinical table"}
        if len(matches) > 1:
            raise ValueError(
                f"{patient_id}: {len(matches)} clinical rows for one PatientID; "
                "refusing to pick one")
        clinical = _allowlisted_clinical(matches[0])
        clinical_values(clinical)  # re-validate; _allowlisted already raised
        self._patient(patient_id)["clinical"] = clinical
        return {"patient_id": patient_id, "clinical": clinical,
                "note": "survival outcome withheld from the agent"}

    def extract_features_from_dicom(self, patient_id: str) -> dict:
        features, meta = extract_features(self.paths, patient_id)
        state = self._patient(patient_id)
        state["features"] = features
        state["dicom_meta"] = meta
        # Derived results belong to the previous extraction; a stale
        # score must not survive re-extraction (e.g. identity scored,
        # then non-identity re-extracted and rejected at scoring).
        state.pop("cox", None)
        state.pop("percentiles", None)
        # Non-finite features (e.g. GLCM on a tiny mask) are missing,
        # reported as None + named -- never serialized as bare NaN and
        # never presented as a measured value. Since Patch F2 the
        # scorer rejects any missing imaging feature rather than
        # median-imputing it, so such a case cannot be scored.
        key = {}
        missing_key = []
        for col, _ in KEY_FEATURES:
            value = float(features[col])
            if math.isfinite(value):
                key[col] = round(value, 4)
            else:
                key[col] = None
                missing_key.append(col)
        nonfinite = sorted(
            col for col, value in features.items()
            if not math.isfinite(float(value)))
        return {
            "patient_id": patient_id,
            "n_features_extracted": len(features),
            "key_features": key,
            "missing_key_features": missing_key,
            "n_nonfinite_features": len(nonfinite),
            "nonfinite_features": nonfinite,
            "dicom": {
                **{k: meta[k] for k in
                   ("ct_slices_present", "roi_names", "mask_voxels",
                    "median_hu_in_mask")},
                # Geometry flags for model-compatibility gating: the
                # training cohort is identity-orientation and Cox
                # scoring rejects non-identity in-plane orientation
                # (extraction itself remains research/QC-valid);
                # missing slices are flagged, not hidden.
                "inplane_identity_orientation":
                    meta["geometry"]["inplane_identity_orientation"],
                "slice_gap_detected": meta["geometry"]["slice_gap_detected"],
            },
        }

    def cox_risk_score(self, patient_id: str) -> dict:
        state = self._patient(patient_id)
        if "clinical" not in state:
            return {"error": "call load_patient first"}
        if "features" not in state:
            return {"error": "call extract_features_from_dicom first"}
        # Orientation gate: DICOM-derived features are scored only
        # when extraction proved in-plane identity orientation, the
        # training-cohort geometry. Non-identity features stay
        # available for research/QC; no risk score (clinical-only
        # included -- this entry produces the combined pathway) and
        # no report scaffold is produced from them. A descending
        # slice stack with identity IOP (diag(1,1,-1) slice order)
        # is identity here; duplicate slice positions never reach
        # this gate (rejected at extraction, 421/422 cohort cases
        # accepted).
        rejection = orientation_scoring_rejection(state.get("dicom_meta"))
        if rejection is not None:
            state.pop("cox", None)
            error_code, message = rejection
            meta = state.get("dicom_meta")
            geometry = meta.get("geometry") if isinstance(meta, dict) else None
            flag = (geometry.get("inplane_identity_orientation")
                    if isinstance(geometry, dict) else None)
            return {
                "patient_id": patient_id,
                "error": message,
                "error_code": error_code,
                "inplane_identity_orientation":
                    flag if isinstance(flag, bool) else None,
            }
        scores = self.scorer.score(state["clinical"], state["features"])
        state["cox"] = scores
        # Disclosure also at top level: a consumer that only reads the
        # tool envelope still cannot miss the imputed/clipped features
        # or mistake a missing M stage for observed M0 (Patch F).
        return {"patient_id": patient_id, "cox": scores,
                "input_quality_disclosure":
                    scores["input_quality"]["disclosure"],
                "m_stage": scores["input_quality"]["m_stage"],
                "legacy_stage_codings":
                    scores["input_quality"]["legacy_stage_codings"],
                "training_cohort": {"n": 422, "events": 373}}

    def cohort_percentile(self, patient_id: str) -> dict:
        state = self._patient(patient_id)
        if "features" not in state:
            return {"error": "call extract_features_from_dicom first"}
        out = {}
        for col, label in KEY_FEATURES:
            dist = sorted(self.distributions["features"][col])
            value = float(state["features"][col])
            if math.isfinite(value):
                out[col] = {
                    "label": label,
                    "value": round(value, 4),
                    "cohort_percentile": round(percentile_of(dist, value), 1),
                    "cohort_median": round(statistics.median(dist), 4),
                    "missing": False,
                }
            else:
                # Missing feature: no value, no percentile (not 0.0).
                out[col] = {
                    "label": label,
                    "value": None,
                    "cohort_percentile": None,
                    "cohort_median": round(statistics.median(dist), 4),
                    "missing": True,
                }
        state["percentiles"] = out
        return {"patient_id": patient_id, "cohort_n": self.distributions["n"],
                "key_feature_percentiles": out}

    def segment_tumor_auto(self, patient_id: str) -> dict:
        vol, ref, spacing, meta = load_ct_and_rtstruct_mask(
            self.paths, patient_id)
        seed = seed_from_mask(vol, ref)
        pred, info = segment_tumor_classical(vol, spacing, seed)
        ref_cm3 = mask_volume_cm3(ref, spacing)
        pred_cm3 = mask_volume_cm3(pred, spacing)
        dice = dice_score(pred, ref)
        fallback = (not pred.any()) or dice < 0.2 or not (0.05 <= pred_cm3 <= 1500)
        result = {
            "patient_id": patient_id,
            "method": info["method"],
            "semi_automatic": True,
            "prior_information": info["prior_information"],
            "stopping_radius_mm": info["stopping_radius_mm"],
            "auto_volume_cm3": round(pred_cm3, 2),
            "provided_mask_volume_cm3": round(ref_cm3, 2),
            "dice_vs_provided_mask": round(dice, 4),
            "fallback_to_provided_mask": bool(fallback),
            "chosen_volume_cm3": round(ref_cm3 if fallback else pred_cm3, 2),
            "evaluation_reference": "tuned-on-sample median Dice 0.654 "
                                    "(IQR 0.492-0.718; 0.597 before "
                                    "failure-analysis revision on the same "
                                    "20 volume-rank-stratified cases; seed "
                                    "derived from the reference mask; "
                                    "reference is the union of all GTVs); "
                                    "results/segmentation_evaluation.md",
            "note": "QC/feasibility only; Cox features still use the "
                    "provided RTSTRUCT mask",
        }
        self._patient(patient_id)["segmentation"] = result
        return result

    def generate_report(self, patient_id: str) -> dict:
        state = self._patient(patient_id)
        if "cox" not in state:
            return {"error": "call cox_risk_score first"}
        if "percentiles" not in state:
            self.cohort_percentile(patient_id)
        return {
            "patient_id": patient_id,
            "clinical": state["clinical"],
            "cox": state["cox"],
            "input_quality_disclosure":
                (state["cox"].get("input_quality") or {}).get(
                    "disclosure") or _input_quality_caveat(state["cox"]),
            "m_stage":
                (state["cox"].get("input_quality") or {}).get("m_stage"),
            "legacy_stage_codings":
                (state["cox"].get("input_quality") or {}).get(
                    "legacy_stage_codings", []),
            "key_feature_percentiles": state["percentiles"],
            "required_sections": [
                "Case summary", "Cox risk score interpretation",
                "Imaging score relative to the clinical-only model",
                "Implications for clinical trial design", "Limitations",
            ],
            "required_caveats": [
                _input_quality_caveat(state["cox"]),
                "Imaging features are a custom extraction, not PyRadiomics-standard",
                "Historical fold-mean C-index: clinical-only 0.554, "
                "clinical+imaging 0.608; pooled OOF in the volume-centered "
                "protocol: clinical 0.5496, log-volume alone 0.6070, "
                "clinical+log-volume 0.5975, clinical+radiomics 0.6064; "
                "radiomics beyond clinical+log-volume is not established "
                "(M5-M3 +0.0088, 95% CI [-0.016, 0.034], conditional on "
                "fixed OOF predictions); predictive power is modest",
                "External locked-model validation did not demonstrate an "
                "imaging increment (delta -0.023, CI includes 0); locked "
                "absolute risks overpredicted mortality by 2.1-2.8x in "
                "the later external re-analysis",
                "The locked model was fit on all 422 training-cohort "
                "patients; for a cohort member this is an in-sample "
                "illustration and the cohort percentile includes that "
                "patient",
                "C-index is not the prognostic-covariate correlation rho; "
                "sample-size figures are conditional simulation estimates, "
                "not demonstrated savings",
                "Research demo on public data, not clinical advice; do not "
                "speculate about this patient's actual survival",
                "If segment_tumor_auto was called: it is a semi-automatic "
                "classical baseline (reference-mask-derived seed point), "
                "tuned-on-sample median Dice 0.654 vs RTSTRUCT union of "
                "GTVs on the same 20 cases used for failure-analysis "
                "revision (0.597 before revision), not a clinical contour",
            ],
            "authoritative_output": "deterministic evidence report assembled "
                                    "in code from tool outputs, with mandatory "
                                    "caveats and the input quality disclosure "
                                    "emitted by code",
            "llm_commentary": "optional research commentary, disabled by "
                              "default, non-authoritative when enabled; "
                              "lexical validation does not guarantee "
                              "semantic factuality",
            "instruction": "If commentary is enabled, write it in English (under 600 words) "
                           "with exactly the required section headings and caveats, "
                           "including the input quality disclosure in Limitations "
                           "naming every imputed and clipped feature and the "
                           "M-stage status (missing M is not M0). "
                           "Label every number with the quantity it reports (model, "
                           "percentile, hazard ratio, C-index, named feature) and copy "
                           "that field's value; code checks each number against its "
                           "labelled field. Do not convert percentiles into proportions "
                           "or probabilities, do not recommend treatment, and do not "
                           "speculate about survival.",
        }
