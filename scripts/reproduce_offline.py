#!/usr/bin/env python3
"""Offline reproduction check: no secrets, no network, no DICOM download.

Verifies, against the committed files only:
  1. Headline numbers quoted in README.md match results/*.json.
  2. The locked Cox models in models/cox_models.json score a synthetic
     patient deterministically (median imputation for missing imaging).
  3. The agent tool declarations are intact.
  4. The classical segmenter recovers a synthetic tumor (skipped
     gracefully if scikit-image is not installed).

The full end-to-end demo (demo.py) additionally needs a local TCIA
NSCLC-Radiomics download and your own GEMINI_API_KEY; see README.md.
Exit code is non-zero if any check fails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

FAILURES: list[str] = []


def check(label: str, actual: float, expected: float, tol: float = 6e-4) -> None:
    # Default tolerance covers rounding to the 3 decimals quoted in README.
    ok = abs(actual - expected) <= tol
    print(f"[{'PASS' if ok else 'FAIL'}] {label}: {actual:.4f} (README: {expected})")
    if not ok:
        FAILURES.append(label)


def load_json(rel: str) -> dict:
    return json.loads((REPO / rel).read_text(encoding="utf-8"))


def check_headline_numbers() -> None:
    modeling = load_json("results/modeling_results.json")
    check("n analyzed", modeling["n_analyzed"], 422, tol=0)
    check("n events", modeling["n_events"], 373, tol=0)
    check("outer CV seed", modeling["cv"]["seed"], 42, tol=0)
    check("inner CV seed", modeling["cv"]["inner_seed"], 123, tol=0)
    for name, mean, sd, pooled in [
        ("clinical", 0.554, 0.027, 0.550),
        ("imaging", 0.597, 0.031, 0.597),
        ("clinical_plus_imaging", 0.608, 0.029, 0.606),
    ]:
        m = modeling["models"][name]
        check(f"{name} CV C-index mean", m["cv_c_index_mean"], mean)
        check(f"{name} CV C-index sd", m["cv_c_index_sd"], sd)
        check(f"{name} pooled OOF C-index", m["pooled_oof_c_index"], pooled)
    gain = modeling["gain_clinical_plus_imaging_vs_clinical"]
    check("paired fold gain mean", gain["paired_fold_gain_mean"], 0.054)
    check("paired fold gain sd", gain["paired_fold_gain_sd"], 0.029)

    pyrad = load_json("results/pyradiomics_comparison.json")["models"]
    check("PyRadiomics imaging-only CV", pyrad["imaging_pyradiomics"]["cv_c_index_mean"], 0.603)
    check("PyRadiomics clinical+imaging CV",
          pyrad["clinical_plus_imaging_pyradiomics"]["cv_c_index_mean"], 0.608)

    ext = load_json("results/external_validation.json")
    check("external n", ext["n"], 144, tol=0)
    check("external events", ext["events"], 51, tol=0)
    check("external clinical C-index", ext["models"]["clinical"]["c_index"], 0.660)
    check("external clinical+imaging C-index",
          ext["models"]["clinical_plus_imaging"]["c_index"], 0.637)
    check("external delta", ext["delta_combined_minus_clinical"]["point"], -0.023)

    adapt = load_json("results/external_validation_adaptation.json")
    check("domain-classifier AUC", adapt["shift_diagnostics"]["domain_classifier_auc_imaging"],
          0.986)
    # README adaptation figures are repeat-CV means (repeat_cv_info).
    for key, expected in [
        ("B_quantile_harmonization_fold_est", 0.627),
        ("D1_refit_imaging_offset_clinical", 0.648),
        ("D2_prior_centered_refit", 0.655),
        ("D3_refit_clinical_only", 0.671),
        ("D3_refit_imaging_only", 0.580),
        ("E1_pooled_cohort_indicator", 0.620),
        ("E2_pooled_no_indicator", 0.599),
    ]:
        check(f"adaptation {key} repeat-mean C-index",
              adapt["repeat_cv_info"][key]["repeat_mean_c"], expected)
    horizon = adapt["A_recalibration"]["combined"]["horizons"]["730"]
    check("2y mortality predicted (locked)", horizon["mean_pred_event_locked"], 0.551)
    check("2y mortality predicted (recalibrated)",
          horizon["mean_pred_event_recalibrated_oof"], 0.203)
    check("2y mortality observed (KM)", horizon["observed_event_prob_km"], 0.205)

    seg = load_json("results/segmentation_evaluation.json")["summary"]
    check("segmentation median Dice", seg["dice_median"], 0.654)
    check("segmentation mean Dice", seg["dice_mean"], 0.616)
    check("segmentation median abs volume error %",
          seg["median_abs_volume_error_pct"], 25.0, tol=0.5)


def check_cox_scoring() -> None:
    from oncology_agent.cox import CoxScorer

    scorer = CoxScorer(REPO / "models" / "cox_models.json")
    clinical = {"age": "70", "clinical.T.Stage": "2", "Clinical.N.Stage": "1",
                "Clinical.M.Stage": "0", "gender": "male"}
    first = scorer.score(clinical, {})
    second = scorer.score(clinical, {})
    deterministic = first == second
    print(f"[{'PASS' if deterministic else 'FAIL'}] Cox scoring is deterministic")
    if not deterministic:
        FAILURES.append("cox determinism")
    for name in ("clinical", "clinical_plus_imaging"):
        pct = first[name]["cohort_percentile"]
        ok = 0.0 <= pct <= 100.0 and first[name]["hazard_ratio_vs_median"] > 0
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: percentile={pct}, "
              f"HR vs median={first[name]['hazard_ratio_vs_median']}, "
              f"CV C-index={first[name]['cv_c_index']}")
        if not ok:
            FAILURES.append(f"cox {name} range")


def check_tools_and_segmentation() -> None:
    from oncology_agent.tools import tool_declarations

    names = [t["name"] for t in tool_declarations()]
    expected = ["load_patient", "extract_features_from_dicom", "cox_risk_score",
                "cohort_percentile", "segment_tumor_auto", "generate_report"]
    ok = names == expected
    print(f"[{'PASS' if ok else 'FAIL'}] tool declarations: {names}")
    if not ok:
        FAILURES.append("tool declarations")

    try:
        import numpy as np

        from oncology_agent.segmentation import dice_score, segment_tumor_classical
    except ImportError as e:
        print(f"[SKIP] synthetic segmentation check ({e}); "
              "install requirements.txt to enable it")
        return
    vol = np.full((80, 80, 40), -800.0, dtype=np.float32)
    rr, cc, zz = np.ogrid[:80, :80, :40]
    sphere = (rr - 40) ** 2 + (cc - 40) ** 2 + ((zz - 20) * 3) ** 2 <= 20 ** 2
    vol[sphere] = 40.0
    try:
        pred, _info = segment_tumor_classical(vol, (1.0, 1.0, 3.0), (40, 40, 20))
    except ImportError as e:  # scikit-image imported lazily by the segmenter
        print(f"[SKIP] synthetic segmentation check ({e}); "
              "install requirements.txt to enable it")
        return
    dice = dice_score(pred, sphere)
    ok = dice > 0.7
    print(f"[{'PASS' if ok else 'FAIL'}] synthetic segmentation Dice={dice:.3f} (> 0.7)")
    if not ok:
        FAILURES.append("synthetic segmentation")


def main() -> int:
    print("Offline reproduction check (no secrets, no network, no DICOM)")
    check_headline_numbers()
    check_cox_scoring()
    check_tools_and_segmentation()
    print("[SKIP] live Gemini demo (demo.py): needs a local TCIA download "
          "and your own GEMINI_API_KEY; see README Quickstart")
    if FAILURES:
        print(f"\nFAILED: {len(FAILURES)} check(s): {FAILURES}")
        return 1
    print("\nAll offline checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
