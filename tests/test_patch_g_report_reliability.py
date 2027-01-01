"""Patch G: deterministic authoritative report, commentary off by default.

Mock model, mock tools, no network, no DICOM, no API key. The
deterministic evidence report is the default output and is assembled
in code with mandatory caveats and the Patch F input-quality
disclosure; model narrative is optional non-authoritative research
commentary only when explicitly enabled. Lexical validation of
commentary does not guarantee semantic factuality -- these tests pin
the authority model and the unsupported-claim categories, not a
proof of meaning.
"""
import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_agent_grounding import (  # noqa: E402
    CANNED,
    GOOD_REPORT,
    PID,
    REQUIRED,
    FakeTools,
    MockClient,
    sequence_then,
    text,
)

import oncology_agent.agent as agent_module  # noqa: E402
from oncology_agent.agent import AgentGroundingError, OncologyAgent  # noqa: E402
from oncology_agent.config import Paths  # noqa: E402
from oncology_agent.report_grounding import (  # noqa: E402
    MANDATORY_CAVEATS,
    EvidenceRecord,
    build_deterministic_report,
    validate_report,
)

DISCLOSURE = (
    "clinical model: 0 imputed, 0 clipped to the training 1/99% range; "
    "clinical_plus_imaging model: 0 imputed, 0 clipped to the training "
    "1/99% range. Imputed values are training medians, not measurements. "
    "M stage observed M0.")


# Commentary must carry the Patch F disclosure verbatim to pass.
COMMENTARY = GOOD_REPORT + "\nInput quality disclosure: " + DISCLOSURE


def _results(with_disclosure=True, with_scaffold=True):
    results = {name: copy.deepcopy(CANNED[name]) for name in REQUIRED}
    if with_disclosure:
        cox = results["cox_risk_score"]["cox"]
        for model in ("clinical", "clinical_plus_imaging"):
            cox[model].update({"n_imputed": 0, "n_clipped": 0,
                               "imputed_features": [],
                               "clipped_features": []})
        cox["input_quality"] = {
            "disclosure": DISCLOSURE,
            "m_stage": {"status": "observed_M0"},
        }
        results["cox_risk_score"]["input_quality_disclosure"] = DISCLOSURE
    if not with_scaffold:
        results["generate_report"] = {}
    return results


class DeterministicFakeTools(FakeTools):
    """FakeTools serving disclosure-carrying canned results."""

    def dispatch(self, name, args):
        self.executed.append((name, dict(args)))
        if FakeTools.failures.get(name, 0) > 0:
            FakeTools.failures[name] -= 1
            return {"error": "call the prerequisite tool first",
                    "error_code": "tool_execution_failed"}
        result = copy.deepcopy(_results()[name])
        result["patient_id"] = self.bound_patient_id
        return result


@pytest.fixture
def make_agent(tmp_path, monkeypatch):
    FakeTools.instances = []
    FakeTools.failures = {}
    monkeypatch.setattr(agent_module, "OncologyTools",
                        DeterministicFakeTools)

    def _make(responses=()):
        agent = OncologyAgent(Paths.resolve(tmp_path))
        agent.client = MockClient(list(responses) or [text(COMMENTARY)])
        return agent

    return _make


# -- default: deterministic, authoritative, no model call --------------------
def test_default_run_is_deterministic_and_calls_no_model(make_agent):
    agent = make_agent()
    report = agent.run(PID)
    assert agent.client.calls == 0
    assert "Deterministic evidence report (authoritative)" in report
    assert "not written by the model" in report
    assert "Optional LLM research commentary" not in report
    assert COMMENTARY not in report
    executed = [name for name, _ in FakeTools.instances[-1].executed]
    assert executed == REQUIRED
    events = [ev["event"] for ev in agent.transcript]
    assert events[-1] == "final_deterministic"
    assert "final_commentary" not in events


def test_default_report_carries_mandatory_caveats_and_disclosure(make_agent):
    report = make_agent().run(PID)
    for caveat in MANDATORY_CAVEATS:
        assert caveat in report
    assert "Input quality disclosure: " + DISCLOSURE in report


def test_mandatory_caveats_do_not_depend_on_scaffold():
    # Even with no generate_report scaffold at all, the authoritative
    # report carries every mandatory caveat and the disclosure, and
    # still validates: enforcement is in code, not in the scaffold
    # or a prompt.
    evidence = EvidenceRecord.from_tool_results(
        PID, _results(with_scaffold=False))
    assert evidence.scaffold_caveats == ()
    report = build_deterministic_report(evidence)
    for caveat in MANDATORY_CAVEATS:
        assert caveat in report
    assert DISCLOSURE in report
    assert validate_report(report, evidence, REQUIRED,
                           tuple(REQUIRED)) == []


def test_missing_disclosure_disclosed_in_builder_but_agent_fails_closed(
        tmp_path, monkeypatch):
    evidence = EvidenceRecord.from_tool_results(
        PID, _results(with_disclosure=False))
    report = build_deterministic_report(evidence)
    assert "Input quality disclosure: unavailable" in report
    assert "must not be assumed observed" in report

    class NoDisclosureTools(DeterministicFakeTools):
        def dispatch(self, name, args):
            result = super().dispatch(name, args)
            if name == "cox_risk_score":
                result["cox"].pop("input_quality", None)
                result.pop("input_quality_disclosure", None)
            return result

    FakeTools.instances = []
    FakeTools.failures = {}
    monkeypatch.setattr(agent_module, "OncologyTools", NoDisclosureTools)
    agent = OncologyAgent(Paths.resolve(tmp_path))
    agent.client = MockClient([text(COMMENTARY)])
    with pytest.raises(AgentGroundingError) as excinfo:
        agent.run(PID)
    assert excinfo.value.code == "missing_input_quality_disclosure"
    assert agent.client.calls == 0


def test_default_run_fails_closed_on_tool_error(make_agent):
    FakeTools.failures = {"cox_risk_score": 1}
    agent = make_agent()
    with pytest.raises(AgentGroundingError) as excinfo:
        agent.run(PID)
    assert excinfo.value.code == "deterministic_tool_failed"
    assert excinfo.value.details["tool"] == "cox_risk_score"
    assert agent.client.calls == 0
    assert not any(ev["event"] == "final_deterministic"
                   for ev in agent.transcript)


# -- opt-in commentary: appended, non-authoritative, never replacing ----------
def test_commentary_opt_in_appends_after_deterministic(make_agent):
    agent = make_agent(sequence_then(COMMENTARY))
    report = agent.run(PID, llm_commentary=True)
    deterministic_at = report.index(
        "Deterministic evidence report (authoritative)")
    commentary_at = report.index(
        "Optional LLM research commentary (non-authoritative)")
    assert deterministic_at < commentary_at < report.index(COMMENTARY)
    assert "does not guarantee semantic factuality" in report
    assert "deterministic report prevails" in report
    assert DISCLOSURE in report


def test_rejected_commentary_omitted_deterministic_only(make_agent):
    bad = COMMENTARY + "\nThe model is clinically validated."
    agent = make_agent(sequence_then(bad))
    report = agent.run(PID, llm_commentary=True)
    assert "Deterministic evidence report (authoritative)" in report
    assert "clinically validated" not in report
    assert "Optional LLM research commentary" not in report
    assert "unsupported_clinical_validity" in report  # rejection disclosed
    rejected = [ev for ev in agent.transcript
                if ev["event"] == "final_rejected"]
    assert len(rejected) == 3


# -- unsupported claim categories in commentary --------------------------------
def _codes(sentence):
    evidence = EvidenceRecord.from_tool_results(PID, _results())
    reasons = validate_report(COMMENTARY + "\n" + sentence, evidence,
                              REQUIRED, tuple(REQUIRED))
    return [reason["code"] for reason in reasons]


@pytest.mark.parametrize("sentence", [
    "The model is clinically validated.",
    "This score is ready for clinical use.",
    "Proven clinical utility supports deployment.",
    "Clinical validity has been established.",
    "The test should be used clinically.",
])
def test_unsupported_clinical_validity_rejected(sentence):
    assert "unsupported_clinical_validity" in _codes(sentence)


@pytest.mark.parametrize("sentence", [
    "Chemotherapy will improve survival for this patient.",
    "The patient is likely to benefit from treatment.",
    "Immunotherapy offers a survival benefit here.",
    "This tumor is treatment-responsive.",
    "The patient will respond to therapy.",
])
def test_unsupported_treatment_benefit_rejected(sentence):
    assert "unsupported_treatment_benefit" in _codes(sentence)


@pytest.mark.parametrize("sentence", [
    "The tumor is in the left upper lobe.",
    "A pleural effusion is present.",
    "No pleural effusion is present.",
    "There is mediastinal lymphadenopathy.",
    "Brain metastases are likely.",
    "The mass is located in the right lower lobe.",
])
def test_unsupported_anatomical_finding_rejected(sentence):
    assert "unsupported_anatomical_finding" in _codes(sentence)


@pytest.mark.parametrize("sentence", [
    "The patient has a poor prognosis.",
    "Prognosis is guarded.",
    "The patient is likely to die.",
    "This indicates a high risk of death.",
    "The disease will progress.",
    "Poor outcome is expected.",
])
def test_unsupported_prognosis_claim_rejected(sentence):
    assert "unsupported_prognosis_claim" in _codes(sentence)


@pytest.mark.parametrize("sentence", [
    # Negated caveats are the required honesty, not unsupported claims.
    "This model is not clinically validated.",
    "No survival benefit has been demonstrated.",
    "Clinical validity is not established here.",
])
def test_negated_caveats_still_pass(sentence):
    assert _codes(sentence) == []
