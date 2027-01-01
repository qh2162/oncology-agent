"""Patch F regression tests: input-quality completeness contract.

Sparse input that Patch B merely flagged (49 of 51 combined-model
features imputed) must be rejected; only training-supported
completeness patterns score, missing M is explicitly distinguished
from observed M0, and every output/report path carries the
deterministic imputed/clipped disclosure. Patch F2 tightened the
scoreable patterns to complete / age-only / T-only (max 1/51
imputed); expectations below marked F2 supersede the Patch F
boundary (<=2 clinical, whole GLCM block) and are pinned in detail
by tests/test_patch_f2_input_quality.py.
"""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.config import Paths  # noqa: E402
from oncology_agent.cox import CoxScorer  # noqa: E402
from oncology_agent.report_grounding import (  # noqa: E402
    EvidenceRecord,
    build_fallback_report,
    validate_report,
)
from oncology_agent.tools import OncologyTools  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
PID = "LUNG1-001"
CLINICAL = {"age": "70", "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
            "Clinical.M.Stage": "0", "gender": "male"}
REQUIRED = ("load_patient", "extract_features_from_dicom", "cox_risk_score",
            "cohort_percentile", "generate_report")


def _scorer():
    return CoxScorer(REPO / "models" / "cox_models.json")


def _median_features(scorer):
    model = scorer.payload["models"]["clinical_plus_imaging"]
    return {f: model["preprocessor"]["median"][i]
            for i, f in enumerate(model["features"])}


def _drop(features, prefix=None, names=()):
    out = dict(features)
    for name in list(out):
        if name in names or (prefix and name.startswith(prefix)):
            out[name] = float("nan")
    return out


# -- sparse-input reproduction -------------------------------------------
def test_49_of_51_imputed_rejected_not_scored():
    # Pre-Patch-F reproduction: age + one imaging feature observed,
    # 49/51 combined features median-imputed, returned percentile
    # 50.2 / HR 1.002 -- a plausible score for a near-empty record.
    scorer = _scorer()
    with pytest.raises(ValueError) as excinfo:
        scorer.score({"age": "70"}, {"shape_volume_cm3": 60.0})
    message = str(excinfo.value)
    assert "unsupported input completeness pattern" in message
    assert "clinical imputed 4/5 exceeds cap 1" in message
    assert "stage imputed 3/3 exceeds cap 1" in message
    assert "shape imputed 8/9 exceeds cap 0" in message
    assert "first_order imputed 25/25 exceeds cap 0" in message
    assert "glcm imputed 12/12 exceeds cap 0" in message
    # Missing M is named as missing in the error, never as M0.
    assert "M stage missing (not M0)" in message


def test_complete_clinical_but_sparse_imaging_rejected():
    scorer = _scorer()
    with pytest.raises(ValueError, match="unsupported input completeness"):
        scorer.score(CLINICAL, {"shape_volume_cm3": 60.0})


# -- boundary cases --------------------------------------------------------
@pytest.mark.parametrize("clinical,imputed", [
    (dict(CLINICAL, age=""), ["age"]),                       # age-only
    (dict(CLINICAL, **{"clinical.T.Stage": ""}), ["T_stage"]),  # T-only
])
def test_scoreable_missing_patterns_score_and_are_disclosed(clinical, imputed):
    # Patch F2: these are the only imputed patterns that score.
    scorer = _scorer()
    scores = scorer.score(clinical, _median_features(scorer))
    assert scores["clinical"]["imputed_features"] == imputed
    assert scores["clinical_plus_imaging"]["n_imputed"] == 1
    for name in imputed:
        assert name in scores["input_quality"]["disclosure"]


@pytest.mark.parametrize("clinical,pattern", [
    (dict(CLINICAL, age="", gender="",
          **{"clinical.T.Stage": ""}), "clinical imputed 3/5"),
    # 2 total but both stage: stage cap binds first.
    (dict(CLINICAL, **{"Clinical.N.Stage": "",
                       "Clinical.M.Stage": ""}), "stage imputed 2/3"),
    (dict(CLINICAL, **{"clinical.T.Stage": "",
                       "Clinical.M.Stage": ""}), "stage imputed 2/3"),
    # Patch F2: within the old caps, still not scoreable patterns.
    (dict(CLINICAL, age="", gender=""), "not scoreable"),
    (dict(CLINICAL, age="", **{"clinical.T.Stage": ""}), "not scoreable"),
    (dict(CLINICAL, **{"Clinical.M.Stage": ""}), "not scoreable"),
    (dict(CLINICAL, age="", **{"Clinical.M.Stage": ""}), "not scoreable"),
    (dict(CLINICAL, **{"Clinical.N.Stage": ""}), "not scoreable"),
    (dict(CLINICAL, gender=""), "not scoreable"),
])
def test_clinical_over_cap_rejected(clinical, pattern):
    scorer = _scorer()
    with pytest.raises(ValueError, match=pattern):
        scorer.score(clinical, _median_features(scorer))


@pytest.mark.parametrize("names,pattern", [
    (("shape_volume_cm3",), "shape imputed 1/9 exceeds cap 0"),
    (("fo_mean",), "first_order imputed 1/25 exceeds cap 0"),
    (("glcm_contrast_mean",), "glcm imputed 1/12 exceeds cap 0"),
])
def test_single_imaging_missing_rejected(names, pattern):
    scorer = _scorer()
    features = _drop(_median_features(scorer), names=names)
    with pytest.raises(ValueError, match=pattern):
        scorer.score(CLINICAL, features)


def test_glcm_11_of_12_missing_rejected():
    scorer = _scorer()
    features = _median_features(scorer)
    glcm = [f for f in features if f.startswith("glcm_")]
    features = _drop(features, names=tuple(glcm[:-1]))
    with pytest.raises(ValueError, match="glcm imputed 11/12 exceeds cap 0"):
        scorer.score(CLINICAL, features)


def test_whole_glcm_block_missing_rejected():
    # Patch F2 supersedes Patch F: the extractor's tiny-mask GLCM
    # mechanism is not evidenced in training, so the whole block
    # missing is rejected like any other imaging missingness.
    scorer = _scorer()
    features = _drop(_median_features(scorer), prefix="glcm_")
    with pytest.raises(ValueError) as excinfo:
        scorer.score(CLINICAL, features)
    message = str(excinfo.value)
    assert "glcm imputed 12/12 exceeds cap 0" in message
    assert "glcm_contrast_mean" in message  # pattern named in error


def test_max_supported_pattern_is_1_of_51():
    # Patch F2: age-only or T-only is the largest imputed count the
    # contract admits; joint age+T (Patch F's 14/51 pattern family)
    # rejects.
    scorer = _scorer()
    for clinical in (dict(CLINICAL, age=""),
                     dict(CLINICAL, **{"clinical.T.Stage": ""})):
        scores = scorer.score(clinical, _median_features(scorer))
        assert scores["clinical_plus_imaging"]["n_imputed"] == 1
        assert scores["clinical_plus_imaging"]["n_observed"] == 50
    with pytest.raises(ValueError, match="unsupported input completeness"):
        scorer.score(dict(CLINICAL, age="",
                          **{"clinical.T.Stage": ""}),
                     _median_features(scorer))


# -- missing M vs observed M0 ---------------------------------------------
def test_missing_m_rejected_and_explicitly_distinguished_from_m0():
    # Patch F2 supersedes Patch F's scored missing-M: M was never
    # missing in training, so it is rejected. The distinction from
    # observed M0 is carried by the error (training-median imputation
    # would use the M0 model input, 0.0) and by the observed status.
    scorer = _scorer()
    features = _median_features(scorer)
    observed = scorer.score(CLINICAL, features)
    assert observed["input_quality"]["m_stage"] == {
        "status": "observed_M0", "observed_value": 0,
        "model_input_M_stage_binary": 0.0,
        "model_input_is_imputed": False,
        "note": "M stage observed as M0; model input "
                "M_stage_binary=0 is measured, not imputed"}
    assert "M_stage_binary" not in observed["clinical"]["imputed_features"]
    with pytest.raises(ValueError) as excinfo:
        scorer.score(dict(CLINICAL, **{"Clinical.M.Stage": ""}), features)
    message = str(excinfo.value)
    assert "clinical missing pattern (M_stage_binary) is not scoreable" \
        in message
    assert "M stage missing (not M0)" in message
    assert "M_stage_binary=0" in message
    assert "do not report as M0" in message


def test_observed_m1_status():
    scorer = _scorer()
    scores = scorer.score(
        dict(CLINICAL, **{"Clinical.M.Stage": "1"}),
        _median_features(scorer))
    m_stage = scores["input_quality"]["m_stage"]
    assert m_stage["status"] == "observed_M1"
    assert m_stage["observed_value"] == 1
    assert m_stage["model_input_is_imputed"] is False


def test_sparse_error_distinguishes_observed_m0():
    scorer = _scorer()
    with pytest.raises(ValueError) as excinfo:
        scorer.score(CLINICAL, {"shape_volume_cm3": 60.0})
    assert "M stage observed as M0" in str(excinfo.value)
    assert "M stage missing" not in str(excinfo.value)


# -- disclosure in every output/report path --------------------------------
def test_disclosure_names_clipped_features():
    scorer = _scorer()
    features = _median_features(scorer)
    features["shape_volume_cm3"] = 1e9
    scores = scorer.score(dict(CLINICAL, age="119"), features)
    disclosure = scores["input_quality"]["disclosure"]
    assert "clinical model: 0 imputed, 1 clipped" in disclosure
    assert "(age)" in disclosure
    assert "shape_volume_cm3" in disclosure
    json.dumps(scores, allow_nan=False)  # strict-JSON output


def test_complete_input_disclosure_and_historical_score_unchanged():
    scorer = _scorer()
    clinical = {"age": "78.7515", "clinical.T.Stage": "2",
                "Clinical.N.Stage": "3", "Clinical.M.Stage": "0",
                "gender": "male"}
    scores = scorer.score(clinical, _median_features(scorer))
    assert scores["clinical"]["risk_score"] == 0.3732
    assert scores["clinical"]["cohort_percentile"] == 98.3
    assert "0 imputed, 0 clipped" in scores["input_quality"]["disclosure"]


def _tools_with_age_missing(tmp_path):
    # Patch F2 scoreable imputed pattern: age-only missing, complete
    # imaging, observed M0. (Patch F's missing-M + GLCM-block fixture
    # is now rejected at scoring; see the F2 tests.)
    row = {"PatientID": PID, "age": "", "gender": "male",
           "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
           "Clinical.M.Stage": "0", "Overall.Stage": "IIb",
           "Histology": "squamous"}
    clinical_csv = tmp_path / "Lung1.clinical.csv"
    with open(clinical_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    paths = Paths.resolve(tmp_path)
    paths.clinical_csv = clinical_csv
    tools = OncologyTools(paths, bound_patient_id=PID)
    load = tools.load_patient(PID)
    features = _median_features(tools.scorer)
    tools.state[PID]["features"] = features
    # Integration (E2+F/F2): features injected directly into tool
    # state must carry the identity-orientation provenance that
    # extraction would have set, or the E2 scoring gate rejects
    # before the completeness policy is reached.
    tools.state[PID]["dicom_meta"] = {
        "geometry": {"inplane_identity_orientation": True}}
    cox = tools.cox_risk_score(PID)
    cohort = tools.cohort_percentile(PID)
    scaffold = tools.generate_report(PID)
    extract = {"n_features_extracted": 46,
               "key_features": {"shape_volume_cm3":
                                features["shape_volume_cm3"]},
               "dicom": {"ct_slices_present": 100, "roi_names": ["GTV"],
                         "mask_voxels": 5000}}
    results = {"load_patient": load,
               "extract_features_from_dicom": extract,
               "cox_risk_score": cox, "cohort_percentile": cohort,
               "generate_report": scaffold}
    return tools, results


def test_tools_and_scaffold_carry_identical_disclosure(tmp_path):
    _, results = _tools_with_age_missing(tmp_path)
    disclosure = results["cox_risk_score"]["input_quality_disclosure"]
    assert disclosure == results["cox_risk_score"]["cox"][
        "input_quality"]["disclosure"]
    assert results["cox_risk_score"]["m_stage"]["status"] == "observed_M0"
    assert results["generate_report"]["input_quality_disclosure"] == \
        disclosure
    caveats = results["generate_report"]["required_caveats"]
    assert any(disclosure in caveat for caveat in caveats)
    assert "1 imputed (age)" in disclosure
    assert "M stage observed as M0" in disclosure


def test_fallback_report_discloses_and_validates(tmp_path):
    _, results = _tools_with_age_missing(tmp_path)
    evidence = EvidenceRecord.from_tool_results(PID, results)
    assert evidence.m_stage_status == "observed_M0"
    assert evidence.input_quality_disclosure == \
        results["cox_risk_score"]["input_quality_disclosure"]
    report = build_fallback_report(evidence, ["test"])
    assert "Input quality disclosure:" in report
    assert "1 imputed (age)" in report
    for name in evidence.clinical_plus_imaging.imputed_features:
        assert name in report
    assert validate_report(report, evidence, list(REQUIRED),
                           REQUIRED) == []


def test_narrative_omitting_disclosure_rejected(tmp_path):
    _, results = _tools_with_age_missing(tmp_path)
    evidence = EvidenceRecord.from_tool_results(PID, results)
    report = build_fallback_report(evidence, ["test"])
    stripped = "\n".join(
        line for line in report.splitlines()
        if "Input quality disclosure" not in line)
    reasons = validate_report(stripped, evidence, list(REQUIRED), REQUIRED)
    assert any(r["code"] == "missing_caveats"
               and "input quality disclosure" in r["caveats"]
               for r in reasons)
