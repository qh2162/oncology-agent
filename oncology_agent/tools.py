"""Agent tools: the operations Gemini can call.

State is per-session and per-patient. Survival outcome columns are never
returned to the model. Tool results are JSON-serializable dicts; errors are
returned as {"error": ...} so the model can recover by calling the
prerequisite tool.

``dispatch`` is the model-facing boundary and enforces, in code rather than
by prompt: an explicit tool allowlist (no attribute lookup by model-supplied
name), exactly one ``patient_id`` argument matching ``LUNG1-<3 digits>``,
and -- when constructed with ``bound_patient_id`` -- that the argument is
the bound patient. Dispatch errors are sanitized: exception text, file
paths, and model-supplied names/values are not echoed back to the model.
Direct method calls remain a trusted in-process API for tests and scripts.
"""
from __future__ import annotations

import csv
import json
import logging
import re
import statistics
import time

from .config import Paths
from .cox import CoxScorer, percentile_of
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

OUTCOME_COLUMNS = {"Survival.time", "deadstatus.event"}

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
                           "load_patient and extract_features_from_dicom first.",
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
                           "numbers, required sections, caveats) for the final "
                           "English report. Requires cox_risk_score first.",
            "parameters": {"type": "object", "properties": {"patient_id": pid},
                           "required": ["patient_id"]},
        },
    ]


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
        with open(self.paths.clinical_csv, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("PatientID") == patient_id:
                    clinical = {k: v for k, v in row.items() if k not in OUTCOME_COLUMNS}
                    self._patient(patient_id)["clinical"] = clinical
                    return {"patient_id": patient_id, "clinical": clinical,
                            "note": "survival outcome withheld from the agent"}
        return {"error": f"patient {patient_id} not in clinical table"}

    def extract_features_from_dicom(self, patient_id: str) -> dict:
        features, meta = extract_features(self.paths, patient_id)
        state = self._patient(patient_id)
        state["features"] = features
        state["dicom_meta"] = meta
        key = {col: round(float(features[col]), 4) for col, _ in KEY_FEATURES}
        return {
            "patient_id": patient_id,
            "n_features_extracted": len(features),
            "key_features": key,
            "dicom": {k: meta[k] for k in
                      ("ct_slices_present", "roi_names", "mask_voxels", "median_hu_in_mask")},
        }

    def cox_risk_score(self, patient_id: str) -> dict:
        state = self._patient(patient_id)
        if "clinical" not in state:
            return {"error": "call load_patient first"}
        if "features" not in state:
            return {"error": "call extract_features_from_dicom first"}
        scores = self.scorer.score(state["clinical"], state["features"])
        state["cox"] = scores
        return {"patient_id": patient_id, "cox": scores,
                "training_cohort": {"n": 422, "events": 373}}

    def cohort_percentile(self, patient_id: str) -> dict:
        state = self._patient(patient_id)
        if "features" not in state:
            return {"error": "call extract_features_from_dicom first"}
        out = {}
        for col, label in KEY_FEATURES:
            dist = sorted(self.distributions["features"][col])
            value = float(state["features"][col])
            out[col] = {
                "label": label,
                "value": round(value, 4),
                "cohort_percentile": round(percentile_of(dist, value), 1),
                "cohort_median": round(statistics.median(dist), 4),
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
            "key_feature_percentiles": state["percentiles"],
            "required_sections": [
                "Case summary", "Cox risk score interpretation",
                "Imaging score relative to the clinical-only model",
                "Implications for clinical trial design", "Limitations",
            ],
            "required_caveats": [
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
                "sample-size savings are assumption-based scenarios only",
                "Research demo on public data, not clinical advice; do not "
                "speculate about this patient's actual survival",
                "If segment_tumor_auto was called: it is a semi-automatic "
                "classical baseline (reference-mask-derived seed point), "
                "tuned-on-sample median Dice 0.654 vs RTSTRUCT union of "
                "GTVs on the same 20 cases used for failure-analysis "
                "revision (0.597 before revision), not a clinical contour",
            ],
            "instruction": "Write the final structured report in English (under 600 words) "
                           "from these numbers only; trust the model scores over intuition "
                           "and cite specific values.",
        }
