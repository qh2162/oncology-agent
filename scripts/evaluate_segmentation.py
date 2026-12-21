"""Evaluate the classical seeded segmenter against RTSTRUCT masks.

Sample: 20 patients evenly spaced by tumor-volume rank across the
422-case cohort (spanning ~1 to ~676 cm3), excluding the 5 development
cases used to set the stopping-radius heuristic (LUNG1-001, LUNG1-027,
LUNG1-175, LUNG1-196, LUNG1-210), so the reported numbers are not
measured on the tuning cases. This is still a feasibility check on one
cohort, not an unbiased external test.

Usage:
    python scripts/evaluate_segmentation.py [--data-root PATH]

Writes results/segmentation_evaluation.json and prints a summary table.
The Markdown report (results/segmentation_evaluation.md) is maintained
alongside it.
"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.config import Paths  # noqa: E402
from oncology_agent.segmentation import (  # noqa: E402
    dice_score,
    load_ct_and_rtstruct_mask,
    mask_volume_cm3,
    seed_from_mask,
    segment_tumor_classical,
)

DEV_CASES = {"LUNG1-001", "LUNG1-027", "LUNG1-175", "LUNG1-196", "LUNG1-210"}
N_EVAL = 20


def select_patients(features_csv: Path) -> list[dict]:
    with open(features_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f)
                if r["PatientID"] not in DEV_CASES]
    rows.sort(key=lambda r: float(r["shape_volume_cm3"]))
    idx = [round(i * (len(rows) - 1) / (N_EVAL - 1)) for i in range(N_EVAL)]
    return [rows[i] for i in idx]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--features-csv", default=None,
                    help="cohort feature table used only to rank tumor "
                         "volumes for sampling")
    args = ap.parse_args()
    paths = Paths.resolve(args.data_root)
    features_csv = Path(args.features_csv) if args.features_csv else (
        paths.data_root / "output" / "features.csv")
    selected = select_patients(features_csv)

    cases = []
    for row in selected:
        pid = row["PatientID"]
        t0 = time.time()
        try:
            vol, ref, spacing, meta = load_ct_and_rtstruct_mask(paths, pid)
            seed = seed_from_mask(vol, ref)
            pred, info = segment_tumor_classical(vol, spacing, seed)
        except Exception as e:  # recorded, not hidden
            cases.append({"patient_id": pid, "error": f"{type(e).__name__}: {e}"})
            print(pid, "ERROR", e, flush=True)
            continue
        ref_cm3 = mask_volume_cm3(ref, spacing)
        pred_cm3 = mask_volume_cm3(pred, spacing)
        inter = int((pred & ref).sum())
        case = {
            "patient_id": pid,
            "roi_names": meta["roi_names"],
            "ref_volume_cm3": round(ref_cm3, 2),
            "pred_volume_cm3": round(pred_cm3, 2),
            "volume_error_pct": round(100.0 * (pred_cm3 - ref_cm3) / ref_cm3, 1),
            "dice": round(dice_score(pred, ref), 4),
            "recall": round(inter / max(int(ref.sum()), 1), 4),
            "precision": round(inter / max(int(pred.sum()), 1), 4),
            "stopping_radius_mm": info["stopping_radius_mm"],
            "runtime_seconds": round(time.time() - t0, 1),
        }
        cases.append(case)
        print(f"{pid} ref={ref_cm3:7.1f} pred={pred_cm3:7.1f} "
              f"dice={case['dice']:.3f} vol_err={case['volume_error_pct']:+.0f}% "
              f"T={info['stopping_radius_mm']:.0f}mm {case['runtime_seconds']}s",
              flush=True)

    ok = [c for c in cases if "dice" in c]
    dices = sorted(c["dice"] for c in ok)

    def pct(p: float) -> float:
        k = (len(dices) - 1) * p
        lo = int(k)
        hi = min(lo + 1, len(dices) - 1)
        return dices[lo] + (dices[hi] - dices[lo]) * (k - lo)

    summary = {
        "n_cases": len(ok),
        "n_errors": len(cases) - len(ok),
        "dice_median": round(statistics.median(dices), 4),
        "dice_q1": round(pct(0.25), 4),
        "dice_q3": round(pct(0.75), 4),
        "dice_mean": round(statistics.mean(dices), 4),
        "dice_min": dices[0],
        "dice_max": dices[-1],
        "median_abs_volume_error_pct": round(statistics.median(
            [abs(c["volume_error_pct"]) for c in ok]), 1),
        "median_runtime_seconds": statistics.median(
            [c["runtime_seconds"] for c in ok]),
    }
    # Size tertiles by reference volume.
    by_size = sorted(ok, key=lambda c: c["ref_volume_cm3"])
    tertiles = {}
    for name, chunk in [("small", by_size[:7]), ("medium", by_size[7:14]),
                        ("large", by_size[14:])]:
        tertiles[name] = {
            "n": len(chunk),
            "ref_volume_range_cm3": [chunk[0]["ref_volume_cm3"],
                                     chunk[-1]["ref_volume_cm3"]],
            "dice_median": round(statistics.median(
                [c["dice"] for c in chunk]), 4),
        }
    out = {
        "method": "seeded geodesic region growing (classical, semi-automatic; "
                  "single seed point prior)",
        "sample": "20 patients evenly spaced by tumor-volume rank, "
                  "5 development cases excluded",
        "summary": summary,
        "by_size_tertile": tertiles,
        "cases": cases,
    }
    dest = (Path(__file__).resolve().parent.parent / "results"
            / "segmentation_evaluation.json")
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(json.dumps(tertiles, indent=2))
    print("wrote", dest)


if __name__ == "__main__":
    main()
