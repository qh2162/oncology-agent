"""Ridge-Cox risk scoring from the exported model JSON.

Models were trained on the full TCIA NSCLC-Radiomics cohort (n=422,
373 events). Historical fold-mean C-index: clinical-only 0.554,
clinical+imaging 0.608 (cv_c_index_reference values are fold means).
Pooled OOF values in the later volume-centered protocol are clinical
0.5496 and clinical+radiomics 0.6064; radiomics beyond clinical +
log-volume is not established. See results/modeling_results.json and
results/volume_centered_summary.md.
"""
from __future__ import annotations

import json
import math
from pathlib import Path


def _num(value: object) -> float:
    """Parse a float, returning NaN for missing/unparseable values."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def clinical_values(clinical: dict) -> dict[str, float]:
    """Feature construction must match the training pipeline."""
    m = _num(clinical.get("Clinical.M.Stage"))
    gender = str(clinical.get("gender", "")).strip().lower()
    return {
        "age": _num(clinical.get("age")),
        "T_stage": _num(clinical.get("clinical.T.Stage")),
        "N_stage": _num(clinical.get("Clinical.N.Stage")),
        "M_stage_binary": 1.0 if (m == m and m > 0) else 0.0,
        "gender_male": 1.0 if gender == "male" else (0.0 if gender == "female" else float("nan")),
    }


def percentile_of(sorted_values: list[float], value: float) -> float:
    """Percentile (0-100) of value within sorted_values; NaN if empty."""
    if not sorted_values:
        return float("nan")
    return 100.0 * sum(1 for x in sorted_values if x <= value) / len(sorted_values)


class CoxScorer:
    """Scores patients with the locked ridge-Cox models in a model JSON."""

    def __init__(self, models_json: str | Path):
        self.payload = json.loads(Path(models_json).read_text(encoding="utf-8"))

    def score(self, clinical: dict, features: dict) -> dict:
        """Risk score, cohort percentile, and HR vs cohort median per model.

        Missing values are median-imputed and all inputs are clipped to
        the training 1/99% range before standardization, matching the
        training preprocessor. Also returns imaging_percentile_shift.
        """
        clin = clinical_values(clinical)
        results = {}
        for name, model in self.payload["models"].items():
            prep = model["preprocessor"]
            score = 0.0
            for i, feat in enumerate(model["features"]):
                raw = clin[feat] if feat in clin else _num(features.get(feat))
                if raw != raw:  # NaN -> training median impute
                    raw = prep["median"][i]
                clipped = min(max(raw, prep["clip_lo_1pct"][i]), prep["clip_hi_99pct"][i])
                z = (clipped - prep["mean"][i]) / prep["sd"][i]
                score += z * model["beta"][i]
            cohort = sorted(model["cohort_risk_scores"])
            results[name] = {
                "risk_score": round(score, 4),
                "cohort_percentile": round(percentile_of(cohort, score), 1),
                "hazard_ratio_vs_median": round(
                    math.exp(score - model["cohort_risk_median"]), 3
                ),
                "cv_c_index": self.payload["cv_c_index_reference"].get(name),
            }
        c = results["clinical"]["cohort_percentile"]
        ci = results["clinical_plus_imaging"]["cohort_percentile"]
        results["imaging_percentile_shift"] = round(ci - c, 1)
        return results
