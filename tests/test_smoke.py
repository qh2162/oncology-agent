"""Smoke tests: no network, no DICOM required.

Run: python3 -m pytest tests/   (or plain python3 tests/test_smoke.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.cox import CoxScorer, percentile_of  # noqa: E402
from oncology_agent.tools import tool_declarations  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def test_tool_declarations():
    names = [t["name"] for t in tool_declarations()]
    assert names == [
        "load_patient",
        "extract_features_from_dicom",
        "cox_risk_score",
        "cohort_percentile",
        "segment_tumor_auto",
        "generate_report",
    ]


def test_percentile():
    assert percentile_of([1.0, 2.0, 3.0, 4.0], 3.0) == 75.0


def test_cox_scorer_shape():
    scorer = CoxScorer(REPO / "models" / "cox_models.json")
    clinical = {
        "age": "70", "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
        "Clinical.M.Stage": "0", "gender": "male",
    }
    # Median imaging features (complete input). Entirely missing
    # imaging is rejected (Patch B); see test_patch_b_input_integrity.py.
    model = scorer.payload["models"]["clinical_plus_imaging"]
    features = {f: model["preprocessor"]["median"][i]
                for i, f in enumerate(model["features"])}
    scores = scorer.score(clinical, features)
    for name in ("clinical", "clinical_plus_imaging"):
        assert 0.0 <= scores[name]["cohort_percentile"] <= 100.0
        assert scores[name]["hazard_ratio_vs_median"] > 0
    assert scores["clinical"]["cv_c_index"] == 0.554
    assert scores["clinical_plus_imaging"]["cv_c_index"] == 0.608


def test_segmentation_synthetic():
    import numpy as np

    from oncology_agent.segmentation import dice_score, segment_tumor_classical

    # Soft-tissue sphere in air: the seeded geodesic segmenter should
    # recover most of it.
    vol = np.full((80, 80, 40), -800.0, dtype=np.float32)
    rr, cc, zz = np.ogrid[:80, :80, :40]
    sphere = (rr - 40) ** 2 + (cc - 40) ** 2 + ((zz - 20) * 3) ** 2 <= 20 ** 2
    vol[sphere] = 40.0
    pred, info = segment_tumor_classical(vol, (1.0, 1.0, 3.0), (40, 40, 20))
    assert dice_score(pred, sphere) > 0.7
    assert info["semi_automatic"] is True


if __name__ == "__main__":
    test_tool_declarations()
    test_percentile()
    test_cox_scorer_shape()
    test_segmentation_synthetic()
    print("smoke tests passed")
