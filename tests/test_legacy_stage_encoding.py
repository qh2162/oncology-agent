"""Legacy stage-code encoding alignment tests.

T=5, N=4, M=3 occur in the training cohort; their meanings are
lost/unknown in the source (TCIA) data dictionary and must not be
reinterpreted as severity. Inference follows the verified historical
training handling: M source codes 0/1/3 binarized M-positive, T=5/N=4
absorbed by preprocessor 1/99% clipping (clip_hi T=4.0, N=3.0), each
with deterministic meaning-unknown legacy disclosure. Every other
out-of-range code (T>=6, N>=5, M=2 or M>=4, negatives, non-integers,
non-numeric, booleans) is rejected. Synthetic input only.
"""
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.cox import (  # noqa: E402
    CoxScorer,
    clinical_values,
    legacy_stage_codings,
)

REPO = Path(__file__).resolve().parent.parent
CLINICAL = {"age": "70", "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
            "Clinical.M.Stage": "0", "gender": "male"}


def _scorer():
    return CoxScorer(REPO / "models" / "cox_models.json")


def _median_features(scorer):
    model = scorer.payload["models"]["clinical_plus_imaging"]
    return {f: model["preprocessor"]["median"][i]
            for i, f in enumerate(model["features"])}


def _with(field, value):
    return dict(CLINICAL, **{field: value})


# -- every supported code -------------------------------------------------

@pytest.mark.parametrize("code", [0, 1, 2, 3, 4, 5])
def test_supported_t_codes(code):
    for value in (code, str(code), float(code)):
        vals = clinical_values(_with("clinical.T.Stage", value))
        assert vals["T_stage"] == float(code)


@pytest.mark.parametrize("code", [0, 1, 2, 3, 4])
def test_supported_n_codes(code):
    for value in (code, str(code), float(code)):
        vals = clinical_values(_with("Clinical.N.Stage", value))
        assert vals["N_stage"] == float(code)


@pytest.mark.parametrize("code,binary", [(0, 0.0), (1, 1.0), (3, 1.0)])
def test_supported_m_codes_binarized_as_training(code, binary):
    for value in (code, str(code), float(code)):
        vals = clinical_values(_with("Clinical.M.Stage", value))
        assert vals["M_stage_binary"] == binary


def test_legacy_codes_disclosed_structured_and_in_sentence():
    scorer = _scorer()
    clinical = {"age": "70", "clinical.T.Stage": "5",
                "Clinical.N.Stage": "4", "Clinical.M.Stage": "3",
                "gender": "male"}
    scores = scorer.score(clinical, _median_features(scorer))
    iq = scores["input_quality"]
    assert iq["legacy_stage_codings"] == [
        {"field": "T_stage", "source_value": 5,
         "meaning": "unknown_legacy_coding",
         "model_handling": "clipped to 4 by the training preprocessor "
                           "1/99% range"},
        {"field": "N_stage", "source_value": 4,
         "meaning": "unknown_legacy_coding",
         "model_handling": "clipped to 3 by the training preprocessor "
                           "1/99% range"},
        {"field": "M_stage", "source_value": 3,
         "meaning": "unknown_legacy_coding",
         "model_handling": "binarized as M-positive "
                           "(M_stage_binary=1), as in training"},
    ]
    assert legacy_stage_codings(clinical) == iq["legacy_stage_codings"]
    disclosure = iq["disclosure"]
    assert "Legacy stage coding with unknown meaning" in disclosure
    assert "not reinterpreted as severity" in disclosure
    assert "T_stage source code 5 clipped to 4" in disclosure
    assert "N_stage source code 4 clipped to 3" in disclosure
    assert "M_stage source code 3 binarized as M-positive" in disclosure
    # T=5/N=4 really are clipped by the frozen preprocessor, by name.
    for model in ("clinical", "clinical_plus_imaging"):
        assert "T_stage" in scores[model]["clipped_features"]
        assert "N_stage" in scores[model]["clipped_features"]
        assert scores[model]["n_imputed"] == 0
    json.dumps(scores, allow_nan=False)


def test_legacy_t5_scores_identically_to_clipped_t4():
    # Training handling: T=5 enters only through clip_hi T=4.0, so the
    # score equals the T=4 score exactly (disclosure differs).
    scorer = _scorer()
    features = _median_features(scorer)
    legacy = scorer.score(_with("clinical.T.Stage", "5"), features)
    clipped = scorer.score(_with("clinical.T.Stage", "4"), features)
    for model in ("clinical", "clinical_plus_imaging"):
        assert legacy[model]["risk_score"] == clipped[model]["risk_score"]
        assert legacy[model]["cohort_percentile"] == \
            clipped[model]["cohort_percentile"]
    assert clipped["input_quality"]["legacy_stage_codings"] == []
    assert "Legacy stage coding" not in \
        clipped["input_quality"]["disclosure"]


def test_legacy_n4_scores_identically_to_clipped_n3():
    scorer = _scorer()
    features = _median_features(scorer)
    legacy = scorer.score(_with("Clinical.N.Stage", "4"), features)
    clipped = scorer.score(_with("Clinical.N.Stage", "3"), features)
    for model in ("clinical", "clinical_plus_imaging"):
        assert legacy[model]["risk_score"] == clipped[model]["risk_score"]


def test_legacy_m3_scores_identically_to_m_positive_not_m0():
    scorer = _scorer()
    features = _median_features(scorer)
    legacy = scorer.score(_with("Clinical.M.Stage", "3"), features)
    m1 = scorer.score(_with("Clinical.M.Stage", "1"), features)
    m0 = scorer.score(_with("Clinical.M.Stage", "0"), features)
    for model in ("clinical", "clinical_plus_imaging"):
        assert legacy[model]["risk_score"] == m1[model]["risk_score"]
        assert legacy[model]["risk_score"] != m0[model]["risk_score"]
    # But never silently reported as observed M1.
    m_stage = legacy["input_quality"]["m_stage"]
    assert m_stage["status"] == "observed_M3_legacy_meaning_unknown"
    assert m_stage["observed_value"] == 3
    assert m_stage["model_input_M_stage_binary"] == 1.0
    assert m_stage["model_input_is_imputed"] is False
    assert "meaning-unknown legacy coding" in m_stage["note"]
    assert "not reinterpreted as severity" in m_stage["note"]
    assert m1["input_quality"]["m_stage"]["status"] == "observed_M1"
    assert m1["input_quality"]["legacy_stage_codings"] == []


def test_no_legacy_codes_no_legacy_disclosure():
    scorer = _scorer()
    scores = scorer.score(CLINICAL, _median_features(scorer))
    assert scores["input_quality"]["legacy_stage_codings"] == []
    assert "Legacy stage coding" not in \
        scores["input_quality"]["disclosure"]
    assert legacy_stage_codings(CLINICAL) == []


def test_legacy_code_with_age_only_missing_still_scores():
    # Legacy coding is present-and-supported, not missingness: the
    # F2 completeness patterns are unchanged.
    scorer = _scorer()
    clinical = dict(_with("clinical.T.Stage", "5"), age="")
    scores = scorer.score(clinical, _median_features(scorer))
    assert scores["clinical"]["imputed_features"] == ["age"]
    assert [e["field"] for e in
            scores["input_quality"]["legacy_stage_codings"]] == ["T_stage"]


# -- every unsupported code -----------------------------------------------

@pytest.mark.parametrize("field,bad", [
    ("clinical.T.Stage", 6), ("clinical.T.Stage", "6"),
    ("clinical.T.Stage", 7), ("clinical.T.Stage", -1),
    ("clinical.T.Stage", "-1"), ("clinical.T.Stage", 2.5),
    ("clinical.T.Stage", "5.5"), ("clinical.T.Stage", "T5"),
    ("clinical.T.Stage", "unknown"), ("clinical.T.Stage", True),
    ("clinical.T.Stage", float("inf")), ("clinical.T.Stage", "inf"),
    ("Clinical.N.Stage", 5), ("Clinical.N.Stage", "5"),
    ("Clinical.N.Stage", 6), ("Clinical.N.Stage", -1),
    ("Clinical.N.Stage", "-1"), ("Clinical.N.Stage", 1.5),
    ("Clinical.N.Stage", "4.5"), ("Clinical.N.Stage", "N4"),
    ("Clinical.N.Stage", "unknown"), ("Clinical.N.Stage", False),
    ("Clinical.N.Stage", float("-inf")),
    ("Clinical.M.Stage", 2), ("Clinical.M.Stage", "2"),
    ("Clinical.M.Stage", 4), ("Clinical.M.Stage", "4"),
    ("Clinical.M.Stage", 5), ("Clinical.M.Stage", -1),
    ("Clinical.M.Stage", "-1"), ("Clinical.M.Stage", 0.5),
    ("Clinical.M.Stage", "3.5"), ("Clinical.M.Stage", "M3"),
    ("Clinical.M.Stage", "unknown"), ("Clinical.M.Stage", True),
    ("Clinical.M.Stage", "nan"),
])
def test_unsupported_stage_codes_rejected(field, bad):
    with pytest.raises(ValueError):
        clinical_values(_with(field, bad))
    scorer = _scorer()
    with pytest.raises(ValueError):
        scorer.score(_with(field, bad), _median_features(scorer))


def test_missing_stage_still_missing_not_legacy():
    # Legitimately missing T remains missing (scoreable T-only
    # pattern); missing N/M remain rejected by completeness, and no
    # legacy disclosure is fabricated for absent codes.
    scorer = _scorer()
    scores = scorer.score(_with("clinical.T.Stage", ""),
                          _median_features(scorer))
    assert scores["input_quality"]["legacy_stage_codings"] == []
    assert math.isnan(clinical_values(
        _with("Clinical.M.Stage", ""))["M_stage_binary"])
    with pytest.raises(ValueError, match="not scoreable"):
        scorer.score(_with("Clinical.M.Stage", ""),
                     _median_features(scorer))
    with pytest.raises(ValueError, match="not scoreable"):
        scorer.score(_with("Clinical.N.Stage", None),
                     _median_features(scorer))


# -- source-table NA missing token (ingestion layer only) -----------------

def test_source_table_na_token_normalized_at_ingestion_only():
    from oncology_agent.tools import _allowlisted_clinical
    row = dict(CLINICAL, age="NA", **{"clinical.T.Stage": "5"})
    clinical = _allowlisted_clinical(row)
    assert clinical["age"] == ""
    assert clinical["clinical.T.Stage"] == "5"
    scorer = _scorer()
    scores = scorer.score(clinical, _median_features(scorer))
    assert scores["clinical"]["imputed_features"] == ["age"]
    assert [e["field"] for e in
            scores["input_quality"]["legacy_stage_codings"]] == ["T_stage"]
    # NA in N/M becomes missing and is rejected by completeness,
    # never scored as N0/M0.
    for field in ("Clinical.N.Stage", "Clinical.M.Stage"):
        clinical = _allowlisted_clinical(dict(CLINICAL, **{field: "NA"}))
        assert clinical[field] == ""
        with pytest.raises(ValueError, match="not scoreable"):
            scorer.score(clinical, _median_features(scorer))
    # No other token is translated, and the scorer's direct-dict
    # contract still rejects a present "NA" as invalid-present.
    for token in ("na", "N/A", "nan", "null", "unknown"):
        with pytest.raises(ValueError, match="invalid present value"):
            _allowlisted_clinical(dict(CLINICAL, age=token))
    with pytest.raises(ValueError, match="invalid present value"):
        clinical_values(dict(CLINICAL, age="NA"))
