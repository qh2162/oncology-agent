"""Evaluate the classical FLAIR whole-tumor segmenter on MSD Task01.

Data: Medical Segmentation Decathlon Task01_BrainTumour (BraTS
2016/2017 subset, CC BY-SA 4.0, public download, no registration).
Only a bounded subset is fetched, by HTTP Range requests against the
official tar archive on S3, so the full 7.4 GB archive is never
downloaded. Fetched cases are cached under ``data/msd_task01/``
(git-ignored).

Sample: 40 labelled cases drawn with seed 42 from the 484 training
cases, excluding BRATS_275..BRATS_294 (duplicates of BRATS_001..020
at a different intensity scale). The first 10 drawn cases are the
development set on which the two z thresholds (seed 1.5, grow 1.35)
were selected; they were then frozen for the remaining 30 evaluation
cases reported in the README. The development and evaluation case
sets are disjoint (one volume per case). No label information is
used by the segmenter (automatic FLAIR-hyperintensity seed), and the
robust z-score normalization is computed per case, so no statistic
is fit across cases.

Usage:
    python scripts/evaluate_brats_segmentation.py [--n-dev 10] [--n-eval 30]

Requires nibabel and requests (evaluation-only dependencies, not
runtime deps):
    pip install nibabel requests

Writes results/brats_segmentation_evaluation.json.
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from oncology_agent.mri_segmentation import segment_whole_tumor_mri  # noqa: E402
from oncology_agent.segmentation import dice_score, mask_volume_cm3  # noqa: E402

ARCHIVE_URL = ("https://msd-for-monai.s3-us-west-2.amazonaws.com/"
               "Task01_BrainTumour.tar")
SEED = 42
DUPLICATES = {f"BRATS_{i:03d}" for i in range(275, 295)}
REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "data" / "msd_task01"


def tar_index() -> list[dict]:
    """Index tar members by walking 512-byte headers via Range GETs."""
    import requests

    cache_file = CACHE / "tar_index.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))
    session = requests.Session()
    total = int(session.head(ARCHIVE_URL, timeout=60)
                .headers["Content-Length"])
    index, offset = [], 0
    while offset < total:
        resp = session.get(
            ARCHIVE_URL,
            headers={"Range": f"bytes={offset}-{offset + 511}"}, timeout=60)
        resp.raise_for_status()
        header = resp.content
        if len(header) < 512 or header.strip(b"\x00") == b"":
            break
        name = header[0:100].split(b"\x00")[0].decode()
        prefix = header[345:500].split(b"\x00")[0].decode()
        if prefix:
            name = f"{prefix}/{name}"
        size = int(header[124:136].split(b"\x00")[0].strip() or b"0", 8)
        index.append({"name": name, "offset": offset + 512, "size": size})
        offset += 512 + ((size + 511) // 512) * 512
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(index), encoding="utf-8")
    return index


def fetch_member(index: list[dict], name: str) -> Path:
    import requests

    # Images and labels share a basename; keep them in separate dirs.
    dest = CACHE / Path(name).parent.name / Path(name).name
    if dest.exists():
        return dest
    member = next(m for m in index if m["name"] == name)
    start, end = member["offset"], member["offset"] + member["size"] - 1
    resp = requests.get(ARCHIVE_URL,
                        headers={"Range": f"bytes={start}-{end}"},
                        timeout=300)
    resp.raise_for_status()
    assert len(resp.content) == member["size"], name
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(resp.content)
    return dest


def load_case(index: list[dict], case_id: str):
    import nibabel as nib
    import numpy as np

    img_path = fetch_member(
        index, f"Task01_BrainTumour/imagesTr/{case_id}.nii.gz")
    lab_path = fetch_member(
        index, f"Task01_BrainTumour/labelsTr/{case_id}.nii.gz")
    img = nib.load(img_path)
    lab = nib.load(lab_path)
    data = np.asanyarray(img.dataobj)  # x, y, z, channel
    flair = data[..., 0].astype(np.float32)  # channel 0 = FLAIR
    label = np.asanyarray(lab.dataobj).astype(np.int16)
    spacing = tuple(float(s) for s in img.header.get_zooms()[:3])
    return flair, label, spacing


def evaluate_case(index: list[dict], case_id: str) -> dict:
    t0 = time.time()
    flair, label, spacing = load_case(index, case_id)
    pred, info = segment_whole_tumor_mri(flair, spacing)
    whole = label > 0
    ref_cm3 = mask_volume_cm3(whole, spacing)
    pred_cm3 = mask_volume_cm3(pred, spacing)
    inter = int((pred & whole).sum())
    subregions = {}
    for value, name in [(1, "edema"), (2, "non_enhancing"),
                        (3, "enhancing")]:
        ref = label == value
        subregions[name] = {
            "ref_volume_cm3": round(mask_volume_cm3(ref, spacing), 2),
            "recall": round(float((pred & ref).sum() / max(int(ref.sum()), 1)), 4),
        }
    return {
        "case_id": case_id,
        "ref_volume_cm3": round(ref_cm3, 2),
        "pred_volume_cm3": round(pred_cm3, 2),
        "volume_error_pct": round(100.0 * (pred_cm3 - ref_cm3) / ref_cm3, 1),
        "dice_whole_tumor": round(dice_score(pred, whole), 4),
        "recall": round(inter / max(int(whole.sum()), 1), 4),
        "precision": round(inter / max(int(pred.sum()), 1), 4),
        "seed_inside_whole_tumor": bool(whole[tuple(info["seed_voxel"])]),
        "seed_z": info["seed_z"],
        "grow_threshold_z": info["grow_threshold_z"],
        "subregion_recall": subregions,
        "runtime_seconds": round(time.time() - t0, 1),
    }


def summarize(cases: list[dict]) -> dict:
    dices = sorted(c["dice_whole_tumor"] for c in cases)

    def pct(p: float) -> float:
        k = (len(dices) - 1) * p
        lo = int(k)
        hi = min(lo + 1, len(dices) - 1)
        return dices[lo] + (dices[hi] - dices[lo]) * (k - lo)

    return {
        "n_cases": len(cases),
        "dice_median": round(statistics.median(dices), 4),
        "dice_q1": round(pct(0.25), 4),
        "dice_q3": round(pct(0.75), 4),
        "dice_mean": round(statistics.mean(dices), 4),
        "dice_min": dices[0],
        "dice_max": dices[-1],
        "median_abs_volume_error_pct": round(statistics.median(
            [abs(c["volume_error_pct"]) for c in cases]), 1),
        "seed_inside_rate": round(statistics.mean(
            [c["seed_inside_whole_tumor"] for c in cases]), 3),
        "median_runtime_seconds": statistics.median(
            [c["runtime_seconds"] for c in cases]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-dev", type=int, default=10)
    ap.add_argument("--n-eval", type=int, default=30)
    ap.add_argument("--dev-only", action="store_true",
                    help="evaluate only the development split (same draw)")
    args = ap.parse_args()

    index = tar_index()
    labelled = sorted(
        Path(m["name"]).stem.replace(".nii", "")
        for m in index
        if "/labelsTr/" in m["name"] and m["name"].endswith(".nii.gz")
        and "/._" not in m["name"])
    pool = [c for c in labelled if c not in DUPLICATES]
    drawn = random.Random(SEED).sample(pool, args.n_dev + args.n_eval)
    dev_ids, eval_ids = drawn[: args.n_dev], drawn[args.n_dev:]
    print(f"labelled={len(labelled)} pool={len(pool)} "
          f"dev={dev_ids} eval={eval_ids}", flush=True)

    results = {}
    splits = [("development", dev_ids)]
    if not args.dev_only:
        splits.append(("evaluation", eval_ids))
    for split, ids in splits:
        cases = []
        for case_id in ids:
            case = evaluate_case(index, case_id)
            cases.append(case)
            print(f"[{split}] {case_id} ref={case['ref_volume_cm3']:6.1f} "
                  f"pred={case['pred_volume_cm3']:6.1f} "
                  f"dice={case['dice_whole_tumor']:.3f} "
                  f"seed_in={case['seed_inside_whole_tumor']} "
                  f"{case['runtime_seconds']}s", flush=True)
        results[split] = {"summary": summarize(cases), "cases": cases}
        print(split, json.dumps(results[split]["summary"]), flush=True)

    out = {
        "dataset": "Medical Segmentation Decathlon Task01_BrainTumour "
                   "(BraTS 2016/2017 subset), CC BY-SA 4.0, public "
                   "download via HTTP Range from the official S3 tar",
        "method": "automatic seeded threshold region growing on FLAIR "
                  "(robust z-score; seed component z>1.5, grow z>1.35, "
                  "thresholds selected on the development split; "
                  "no label information used)",
        "development_note": "the CT baseline's geodesic stopping radius "
                            "was tried first on the development split: "
                            "median Dice 0.405 (under-segmentation); "
                            "replaced by the threshold stopping rule",
        "sample": f"{args.n_dev} development + {args.n_eval} evaluation "
                  f"cases, seed {SEED}, duplicates BRATS_275-294 excluded",
        "nsclc_ct_reference": "median Dice 0.654 (IQR 0.492-0.718), "
                              "20 cases, semi-automatic seeded CT baseline",
        "literature_context": "published nnU-Net whole-tumor Dice on "
                              "BraTS/MSD is around 0.90 (literature, "
                              "not measured here)",
        **results,
    }
    dest = REPO / "results" / "brats_segmentation_evaluation.json"
    dest.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", dest)


if __name__ == "__main__":
    main()
