"""Model provenance and integrity tests. No network, no DICOM.

The shipped model assets are pinned by SHA-256 in
models/model_manifest.json; see docs/model_provenance.md for what the
agent executes, how it reconciles with the Phase 4B-0 locked models,
and which provenance evidence is missing.
"""
import hashlib
import importlib.util
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.config import Paths  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def _load_verifier():
    spec = importlib.util.spec_from_file_location(
        "verify_model_integrity", REPO / "scripts" / "verify_model_integrity.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_model_integrity_verification_passes():
    assert _load_verifier().verify(REPO) == []


def test_agent_executes_the_manifest_model_file(tmp_path):
    manifest = json.loads(
        (REPO / "models" / "model_manifest.json").read_text(encoding="utf-8"))
    paths = Paths.resolve(tmp_path)
    assert paths.cox_models_json == REPO / manifest["executed_model_file"]
    assert paths.cohort_distributions_json == (
        REPO / manifest["reference_distribution_file"])


def test_executed_models_are_clinical_and_combined_only():
    payload = json.loads(
        (REPO / "models" / "cox_models.json").read_text(encoding="utf-8"))
    assert sorted(payload["models"]) == ["clinical", "clinical_plus_imaging"]
    assert payload["models"]["clinical"]["lambda"] == 10.0
    assert payload["models"]["clinical_plus_imaging"]["lambda"] == 1000.0
    assert len(payload["models"]["clinical"]["features"]) == 5
    assert len(payload["models"]["clinical_plus_imaging"]["features"]) == 51
    # Imaging-only, log-volume (M2/M3), and PyRadiomics (M7) models are
    # not shipped and cannot be scored by the agent.
    assert "imaging" not in payload["models"]
    assert not any("log" in f or "pyradiomics" in f
                   for m in payload["models"].values() for f in m["features"])
    # No baseline hazard: relative scores only, no absolute risk.
    assert "baseline" not in payload


def test_tampered_model_asset_is_detected(tmp_path):
    for rel in ("models", "results"):
        shutil.copytree(REPO / rel, tmp_path / rel)
    target = tmp_path / "models" / "cox_models.json"
    payload = json.loads(target.read_text(encoding="utf-8"))
    payload["models"]["clinical"]["beta"][0] += 0.1
    target.write_text(json.dumps(payload), encoding="utf-8")
    failures = _load_verifier().verify(tmp_path)
    assert any("sha256 models/cox_models.json" in f for f in failures)


def test_manifest_hashes_match_assets_on_disk():
    manifest = json.loads(
        (REPO / "models" / "model_manifest.json").read_text(encoding="utf-8"))
    for asset in manifest["assets"]:
        data = (REPO / asset["path"]).read_bytes()
        assert hashlib.sha256(data).hexdigest() == asset["sha256"]
        assert len(data) == asset["bytes"]
