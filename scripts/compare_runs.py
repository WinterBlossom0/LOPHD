"""Report paired training-seed effects separately for each benchmark."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lophd.summarize import LABELS, read_runs


def compare(root, svamp=None):
    folders = {"ARC-Challenge": root / "arc", "GSM8K": root / "gsm8k"}
    if svamp:
        folders = {"SVAMP": svamp, **folders}
    fig, axes = plt.subplots(1, len(folders), figsize=(12, 3.9), sharey=True, layout="constrained")
    with (root / "comparison.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "task",
                "condition",
                "seeds",
                "mean_accuracy_pct",
                "sd_accuracy_pp",
                "mean_difference_vs_OPHD_pp",
                "sd_difference_pp",
                "wins",
                "ties",
                "losses",
            ]
        )
        for ax, (task, folder) in zip(axes, folders.items(), strict=True):
            runs = read_runs(
                folder, task={"ARC-Challenge": "arc", "SVAMP": "svamp", "GSM8K": "gsm8k"}[task]
            )
            if set(runs) != set(range(1, 6)):
                raise ValueError("Expected five paired seeds")
            # The verifier gives 0, 1/4, 1/2, 3/4 or 1 credit for each of 300 questions.
            counts = np.rint(
                np.array([[runs[s][arm][1] for arm in LABELS] for s in sorted(runs)]) * 1200
            ).astype(int)
            for j, label in enumerate(LABELS.values()):
                scores = counts[:, j] / 12
                delta = (counts[:, j] - counts[:, 0]) / 12
                writer.writerow(
                    [
                        task,
                        label,
                        len(runs),
                        *map(
                            lambda x: round(float(x), 4),
                            (scores.mean(), scores.std(ddof=1), delta.mean(), delta.std(ddof=1)),
                        ),
                        *(
                            [
                                int((delta > 0).sum()),
                                int((delta == 0).sum()),
                                int((delta < 0).sum()),
                            ]
                            if j
                            else ["", "", ""]
                        ),
                    ]
                )
                if not j:
                    continue
                color = ("#03665c", "#ad461f")[j - 1]
                ax.scatter(
                    j + np.linspace(-0.14, 0.14, len(runs)), delta, color=color, alpha=0.76, s=35
                )
                ax.hlines(delta.mean(), j - 0.24, j + 0.24, color=color, linewidth=3)
            ax.axhline(0, color="#475569", linewidth=1, ls="--")
            ax.set_xticks([1, 2], ["Teacher\nmemory", "Student\nmemory"])
            ax.set_xlim(0.48, 2.52)
            ax.set_title(task)
            ax.grid(axis="y", alpha=0.16)
            ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_ylabel("Accuracy difference vs OPHD (points)")
    fig.suptitle(
        "LOPHD compared with OPHD   /   Each dot is one paired seed. Bars show the mean.",
        fontsize=13,
    )
    fig.savefig(root / "comparison.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--svamp", type=Path)
    args = parser.parse_args()
    compare(args.root, args.svamp)
