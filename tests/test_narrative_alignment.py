"""Regression tests for volume-centered narrative alignment (Patch A)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.tools import OncologyTools  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def _read(rel: str) -> str:
    return (REPO / rel).read_text(encoding="utf-8")


def test_generate_report_scaffold_carries_bounds():
    tools = OncologyTools.__new__(OncologyTools)
    tools.state = {
        "LUNG1-001": {
            "clinical": {},
            "cox": {},
            "percentiles": {},
        }
    }
    scaffold = tools.generate_report("LUNG1-001")
    assert "Imaging score relative to the clinical-only model" in (
        scaffold["required_sections"]
    )
    caveats = " ".join(scaffold["required_caveats"])
    for required in [
        "Historical fold-mean",
        "0.5496",
        "0.6070",
        "0.5975",
        "0.6064",
        "not established",
        "delta -0.023",
        "2.1-2.8x",
        "in-sample",
        "tuned-on-sample",
        "0.597 before revision",
        "union of",
    ]:
        assert required in caveats


def test_public_narrative_has_no_unbounded_claims():
    combined = "\n".join(
        _read(rel)
        for rel in [
            "README.md",
            "docs/technical_overview.md",
            "examples/report_LUNG1-001.md",
            "examples/report_LUNG1-091.md",
            "oncology_agent/tools.py",
            "oncology_agent/cox.py",
        ]
    )
    for forbidden in [
        "What imaging adds over the clinical-only model",
        "What Imaging Adds Over the Clinical-Only Model",
        "calibration transports after",
        "Calibration transports after",
        "imaging percentile shift of -22.7%",
        "T3 N0 M0",
        "business case for\nimaging-enhanced",
    ]:
        assert forbidden not in combined
    for required in [
        "log-volume alone 0.6070",
        "radiomics beyond clinical + log-volume is not established",
        "conditional simulation",
        "in-sample illustration",
        "tuned-on-sample",
    ]:
        assert required in combined


def test_example_stage_and_shift_units():
    report_091 = _read("examples/report_LUNG1-091.md")
    report_001 = _read("examples/report_LUNG1-001.md")
    assert "T3 N2 M0" in report_091
    assert "-22.7 percentage points" in report_001


def test_reproduce_checks_volume_brats_sarcoma_headlines():
    script = _read("scripts/reproduce_offline.py")
    for required in [
        "volume_centered_summary.json",
        "brats_segmentation_evaluation.json",
        "sarcoma_cross_cancer_evaluation.json",
        "recomputed from per-case rows",
        "Outcomes are not shipped",
    ]:
        assert required in script
