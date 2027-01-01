#!/usr/bin/env python3
"""Verify the shipped Cox model assets against models/model_manifest.json.

Standard library only; no network, no DICOM, no refitting. Checks:

1. SHA-256 and byte size of every asset listed in the manifest.
2. Structural invariants of models/cox_models.json: exactly the two
   executed models (clinical, clinical_plus_imaging), feature order
   equal to the manifest schema, coefficient/preprocessor lengths,
   finite values, positive sd, ordered clip bounds, lambda consistent
   with the recorded inner-CV scores (largest lambda at the maximum),
   and cohort risk scores of length n_train whose median matches the
   stored median to rounding (scores are stored at 6 decimals).
3. Cross-file consistency: the clinical block of the combined model
   reuses the clinical model's preprocessor statistics exactly;
   cohort_feature_distributions.json medians equal the combined
   model's preprocessor medians exactly for the 10 shipped features;
   cv_c_index_reference equals the fold-mean C-indices in
   results/modeling_results.json rounded to 3 decimals; the external
   validation file names models/cox_models.json as its locked model.
4. The shipped file carries no baseline hazard, so no absolute-risk
   output can be derived from it (documented, not a defect to fix by
   silently substituting another model file).

Exit code is non-zero if any check fails. See docs/model_provenance.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PREPROCESSOR_KEYS = ("median", "clip_lo_1pct", "clip_hi_99pct", "mean", "sd")


def _load(repo: Path, rel: str) -> dict:
    return json.loads((repo / rel).read_text(encoding="utf-8"))


def verify(repo: Path = REPO) -> list[str]:
    """Return a list of failure messages; empty means all checks pass."""
    failures: list[str] = []

    def check(label: str, ok: bool) -> None:
        print(f"[{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            failures.append(label)

    manifest = _load(repo, "models/model_manifest.json")
    for asset in manifest["assets"]:
        path = repo / asset["path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(f"sha256 {asset['path']}", digest == asset["sha256"])
        check(f"bytes {asset['path']}", path.stat().st_size == asset["bytes"])

    payload = _load(repo, "models/cox_models.json")
    check("executed model file is models/cox_models.json",
          manifest["executed_model_file"] == "models/cox_models.json")
    check("exactly two executed models",
          sorted(payload["models"]) == ["clinical", "clinical_plus_imaging"])
    check("imaging-only model is a CV reference, not shipped",
          "imaging" in payload["cv_c_index_reference"]
          and "imaging" not in payload["models"])
    check("no baseline hazard in shipped file",
          "baseline" not in payload
          and all("baseline" not in m for m in payload["models"].values()))
    check("training record matches manifest",
          payload["n_train"] == manifest["training_record"]["n_train"] == 422
          and payload["n_events"] == manifest["training_record"]["n_events"] == 373
          and payload["generated_at"]
          == manifest["training_record"]["generated_at"])

    for name, model in payload["models"].items():
        record = manifest["models"][name]
        features = model["features"]
        check(f"{name}: feature order matches manifest schema",
              features == record["features"]
              and len(features) == record["n_features"]
              and len(set(features)) == len(features))
        check(f"{name}: lambda matches manifest",
              model["lambda"] == record["lambda"])
        inner = model["inner_cv_pooled_c_index_by_lambda"]
        best = max(inner.values())
        chosen = max(float(k) for k, v in inner.items() if v == best)
        check(f"{name}: lambda is the largest inner-CV maximizer",
              chosen == model["lambda"])
        check(f"{name}: beta length and finiteness",
              len(model["beta"]) == len(features)
              and all(math.isfinite(b) for b in model["beta"]))
        prep = model["preprocessor"]
        check(f"{name}: preprocessor lengths and finiteness",
              all(len(prep[k]) == len(features)
                  and all(math.isfinite(x) for x in prep[k])
                  for k in PREPROCESSOR_KEYS))
        check(f"{name}: sd positive, clip bounds ordered, median in range",
              all(sd > 0 for sd in prep["sd"])
              and all(lo <= med <= hi for lo, med, hi in zip(
                  prep["clip_lo_1pct"], prep["median"], prep["clip_hi_99pct"])))
        cohort = model["cohort_risk_scores"]
        check(f"{name}: cohort risk scores n and median",
              len(cohort) == payload["n_train"]
              and all(math.isfinite(x) for x in cohort)
              and abs(statistics.median(cohort)
                      - model["cohort_risk_median"]) <= 5e-7)

    clinical = payload["models"]["clinical"]
    combined = payload["models"]["clinical_plus_imaging"]
    check("combined model starts with the clinical schema",
          combined["features"][:5] == clinical["features"])
    check("clinical preprocessor statistics reused exactly in combined model",
          all(combined["preprocessor"][k][:5] == clinical["preprocessor"][k]
              for k in PREPROCESSOR_KEYS))

    distributions = _load(repo, "models/cohort_feature_distributions.json")
    check("reference distributions n matches training cohort",
          distributions["n"] == payload["n_train"])
    for feature, values in distributions["features"].items():
        index = combined["features"].index(feature)
        check(f"reference distribution {feature}: sorted, n, median exact",
              len(values) == payload["n_train"]
              and values == sorted(values)
              and all(math.isfinite(x) for x in values)
              and statistics.median(values)
              == combined["preprocessor"]["median"][index])

    modeling = _load(repo, "results/modeling_results.json")
    for name in ("clinical", "imaging", "clinical_plus_imaging"):
        check(f"cv_c_index_reference[{name}] is the modeling fold mean",
              payload["cv_c_index_reference"][name]
              == round(modeling["models"][name]["cv_c_index_mean"], 3))
    external = _load(repo, "results/external_validation.json")
    check("external validation locked model file is the shipped file",
          external["training_reference"]["locked_model_file"]
          == "models/cox_models.json"
          and external["training_reference"]["n"] == payload["n_train"])
    return failures


def main() -> int:
    failures = verify()
    if failures:
        print(f"\n{len(failures)} check(s) failed")
        return 1
    print("\nAll model integrity checks passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
