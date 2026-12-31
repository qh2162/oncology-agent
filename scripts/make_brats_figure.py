"""Figure for the BraTS/MSD whole-tumor evaluation, from the shipped
per-case metrics only (no MRI data): per-case Dice by split and
median subregion recall on the evaluation split.

Reads results/brats_segmentation_evaluation.json, writes
figures/brats_dice.png. Requires matplotlib (figure-only dependency).
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    data = json.loads(
        (REPO / "results" / "brats_segmentation_evaluation.json")
        .read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6),
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for i, split in enumerate(["development", "evaluation"]):
        cases = data[split]["cases"]
        dices = sorted(c["dice_whole_tumor"] for c in cases)
        axes[0].scatter([i] * len(dices), dices, s=28, alpha=0.75,
                        edgecolors="white", linewidths=0.5, zorder=3)
        summary = data[split]["summary"]
        axes[0].plot([i - 0.22, i + 0.22],
                     [summary["dice_median"]] * 2, color="black", lw=2)
        axes[0].annotate(f"median {summary['dice_median']:.3f}",
                         (i, summary["dice_median"]),
                         textcoords="offset points", xytext=(-58, 4),
                         fontsize=9)
    axes[0].axhline(0.90, color="grey", ls="--", lw=1)
    axes[0].annotate("nnU-Net literature ~0.90", (0.02, 0.912),
                     fontsize=8, color="grey", ha="left")
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["development\n(n=10, thresholds\nselected here)",
                             "evaluation\n(n=30, held out)"])
    axes[0].set_ylabel("whole-tumor Dice")
    axes[0].set_ylim(0.1, 1.02)
    axes[0].grid(axis="y", alpha=0.3)

    regions = ["edema", "non_enhancing", "enhancing"]
    labels = ["edema", "non-enhancing", "enhancing"]
    cases = data["evaluation"]["cases"]
    medians = []
    for region in regions:
        recalls = sorted(c["subregion_recall"][region]["recall"]
                         for c in cases)
        medians.append(recalls[len(recalls) // 2] if len(recalls) % 2
                       else 0.5 * (recalls[len(recalls) // 2 - 1]
                                   + recalls[len(recalls) // 2]))
    axes[1].bar(labels, medians, color="#4C72B0", alpha=0.85)
    for x, value in enumerate(medians):
        axes[1].annotate(f"{value:.2f}", (x, value),
                         textcoords="offset points", xytext=(0, 3),
                         ha="center", fontsize=9)
    axes[1].set_ylabel("median recall (evaluation, n=30)")
    axes[1].set_ylim(0, 1.08)
    axes[1].grid(axis="y", alpha=0.3)
    plt.setp(axes[1].get_xticklabels(), rotation=18, ha="right")

    fig.tight_layout()
    out = REPO / "figures" / "brats_dice.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
