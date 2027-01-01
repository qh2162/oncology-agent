"""Unit tests for core functions. No network, no DICOM, no API key.

Run: python3 -m pytest tests/
"""
import csv
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.config import Paths  # noqa: E402
from oncology_agent.cox import CoxScorer, clinical_values, percentile_of  # noqa: E402
from oncology_agent.gemini_client import GeminiClient  # noqa: E402
from oncology_agent.segmentation import dice_score, mask_volume_cm3, seed_from_mask  # noqa: E402
from oncology_agent.tools import OncologyTools, tool_declarations  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
CLINICAL = {"age": "70", "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
            "Clinical.M.Stage": "0", "gender": "male"}


# -- cox.py ---------------------------------------------------------------
def test_clinical_values_encoding():
    vals = clinical_values(CLINICAL)
    assert vals == {"age": 70.0, "T_stage": 2.0, "N_stage": 1.0,
                    "M_stage_binary": 0.0, "gender_male": 1.0}
    vals = clinical_values({"age": "", "clinical.T.Stage": "3",
                            "Clinical.N.Stage": "2", "Clinical.M.Stage": "1",
                            "gender": "Female"})
    assert math.isnan(vals["age"])
    assert vals["M_stage_binary"] == 1.0
    assert vals["gender_male"] == 0.0
    # Patch F2: legitimately missing gender encodes NaN; a present
    # "unknown" is invalid-present and rejected, not imputed.
    assert math.isnan(clinical_values({"gender": ""})["gender_male"])
    with pytest.raises(ValueError, match="invalid present value for gender"):
        clinical_values({"gender": "unknown"})


def test_percentile_of_edges():
    assert percentile_of([], 1.0) != percentile_of([], 1.0)  # NaN
    assert percentile_of([1.0, 2.0, 3.0], 0.5) == 0.0
    assert percentile_of([1.0, 2.0, 3.0], 3.0) == 100.0
    assert percentile_of([1.0, 2.0, 3.0, 4.0], 2.0) == 50.0


def test_cox_scorer_deterministic_and_clipped():
    scorer = CoxScorer(REPO / "models" / "cox_models.json")
    model = scorer.payload["models"]["clinical_plus_imaging"]
    median_features = {f: model["preprocessor"]["median"][i]
                       for i, f in enumerate(model["features"])}
    assert scorer.score(CLINICAL, median_features) == scorer.score(
        CLINICAL, median_features)
    # Entirely missing imaging is rejected, not median-scored (Patch B).
    with pytest.raises(ValueError, match="no finite imaging"):
        scorer.score(CLINICAL, {})
    # Extreme imaging values are clipped to the training 1/99% range, so
    # absurd inputs cannot produce absurd scores.
    extreme = {f: 1e12 for f in scorer.payload["models"]["clinical_plus_imaging"]["features"]}
    scores = scorer.score(CLINICAL, extreme)
    assert 0.0 <= scores["clinical_plus_imaging"]["cohort_percentile"] <= 100.0
    assert math.isfinite(scores["clinical_plus_imaging"]["risk_score"])
    # Imaging percentile shift is the difference of the two percentiles.
    shift = (scores["clinical_plus_imaging"]["cohort_percentile"]
             - scores["clinical"]["cohort_percentile"])
    assert scores["imaging_percentile_shift"] == pytest.approx(shift, abs=0.05)


# -- config.py ------------------------------------------------------------
def test_paths_resolve_flat_and_nested_layouts(tmp_path):
    (tmp_path / "Lung1.clinical.csv").write_text("PatientID\n", encoding="utf-8")
    (tmp_path / "series_list.csv").write_text("PatientID\n", encoding="utf-8")
    (tmp_path / "dicom").mkdir()
    paths = Paths.resolve(tmp_path)
    assert paths.clinical_csv == tmp_path / "Lung1.clinical.csv"
    assert paths.series_list_csv == tmp_path / "series_list.csv"
    assert paths.dicom_dir == tmp_path / "dicom"
    assert paths.cox_models_json == REPO / "models" / "cox_models.json"

    nested = tmp_path / "nested"
    (nested / "data" / "dicom").mkdir(parents=True)
    (nested / "output").mkdir()
    (nested / "data" / "Lung1.clinical.csv").write_text("PatientID\n", encoding="utf-8")
    (nested / "output" / "series_list.csv").write_text("PatientID\n", encoding="utf-8")
    paths = Paths.resolve(nested)
    assert paths.clinical_csv == nested / "data" / "Lung1.clinical.csv"
    assert paths.series_list_csv == nested / "output" / "series_list.csv"


def test_paths_resolve_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("ONCOLOGY_DATA_ROOT", str(tmp_path))
    assert Paths.resolve().data_root == tmp_path


# -- tools.py -------------------------------------------------------------
def _tools_with_clinical_csv(tmp_path):
    clinical_csv = tmp_path / "Lung1.clinical.csv"
    with open(clinical_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["PatientID", "age", "gender", "clinical.T.Stage",
                           "Clinical.N.Stage", "Clinical.M.Stage",
                           "Survival.time", "deadstatus.event"])
        writer.writeheader()
        writer.writerow({"PatientID": "LUNG1-TEST", "age": "70", "gender": "male",
                         "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
                         "Clinical.M.Stage": "0", "Survival.time": "999",
                         "deadstatus.event": "1"})
    paths = Paths.resolve(tmp_path)
    paths.clinical_csv = clinical_csv
    return OncologyTools(paths)


def test_load_patient_withholds_outcome(tmp_path):
    tools = _tools_with_clinical_csv(tmp_path)
    result = tools.load_patient("LUNG1-TEST")
    assert "Survival.time" not in result["clinical"]
    assert "deadstatus.event" not in result["clinical"]
    assert result["clinical"]["age"] == "70"
    assert "error" in tools.load_patient("LUNG1-MISSING")


def test_tool_prerequisites_and_unknown_tool(tmp_path):
    tools = _tools_with_clinical_csv(tmp_path)
    assert tools.dispatch("no_such_tool", {})["error"].startswith("unknown tool")
    assert tools.dispatch("_patient", {"patient_id": "x"})["error"].startswith("unknown tool")
    assert "load_patient first" in tools.cox_risk_score("LUNG1-TEST")["error"]
    tools.load_patient("LUNG1-TEST")
    assert "extract_features_from_dicom first" in tools.cox_risk_score("LUNG1-TEST")["error"]
    assert "cox_risk_score first" in tools.generate_report("LUNG1-TEST")["error"]


def test_tool_declarations_schema():
    for decl in tool_declarations():
        assert decl["description"]
        params = decl["parameters"]
        assert params["type"] == "object"
        assert params["required"] == ["patient_id"]
        assert "patient_id" in params["properties"]


# -- gemini_client.py -----------------------------------------------------
def test_gemini_client_requires_env_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = GeminiClient()
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        client.generate([{"role": "user", "parts": [{"text": "hi"}]}])


# -- segmentation.py ------------------------------------------------------
def test_dice_and_volume_helpers():
    import numpy as np

    a = np.zeros((4, 4, 4), bool)
    a[:2] = True
    assert dice_score(a, a) == 1.0
    assert dice_score(a, ~a) == 0.0
    assert dice_score(np.zeros_like(a), np.zeros_like(a)) == 1.0
    # 32 voxels at 1x1x3 mm = 96 mm3 = 0.096 cm3.
    assert mask_volume_cm3(a, (1.0, 1.0, 3.0)) == pytest.approx(0.096)


def test_seed_from_mask_picks_solid_voxel():
    import numpy as np

    vol = np.full((21, 21, 21), -800.0, dtype=np.float32)
    mask = np.zeros_like(vol, bool)
    mask[5:16, 5:16, 5:16] = True
    vol[mask] = 40.0
    vol[10, 10, 10] = -800.0  # cavity at the centroid
    seed = seed_from_mask(vol, mask)
    assert mask[seed]
    assert vol[seed] == 40.0
    with pytest.raises(ValueError, match="empty"):
        seed_from_mask(vol, np.zeros_like(mask))


# -- committed results sanity ---------------------------------------------
def test_committed_model_files_consistent():
    models = json.loads((REPO / "models" / "cox_models.json").read_text(encoding="utf-8"))
    assert models["n_train"] == 422
    assert models["cv_c_index_reference"] == {
        "clinical": 0.554, "imaging": 0.597, "clinical_plus_imaging": 0.608}
    dist = json.loads(
        (REPO / "models" / "cohort_feature_distributions.json").read_text(encoding="utf-8"))
    assert dist["n"] == 422
    assert all(len(v) == 422 for v in dist["features"].values())
