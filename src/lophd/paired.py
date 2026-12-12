"""Secondary analysis by overlap of SVAMP story text after replacing digits."""

import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

from .summarize import LABELS, read_runs
from .tasks import examples


def pattern(row):
    return re.sub(r"\d+", "#", row["Body"])


def analyze(folder):
    runs = read_runs(folder, task="svamp")
    train, test = examples("svamp", "train"), examples("svamp", "test")
    base = json.loads((folder / "base.json").read_text())
    if base["ids"] != [r["ID"] for r in test]:
        raise ValueError("Mismatched SVAMP test order")
    patterns = {pattern(row) for row in train}
    novel = np.array([pattern(row) not in patterns for row in test])
    table = []
    for seed in sorted(runs):
        arms = []
        for condition in LABELS:
            path = folder / f"{seed}-{condition}.jsonl"
            row = json.loads(path.read_text().splitlines()[-1])
            arms.append(row["per_prompt"])
        table.append(arms)
    table = np.array(table)
    with (folder / "paired.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "subset",
                "questions",
                "seed",
                "base_pct",
                "OPHD_pct",
                "LOPHD_teacher_memory_pct",
                "LOPHD_student_memory_pct",
                "teacher_minus_OPHD_pp",
                "student_minus_OPHD_pp",
                "student_minus_teacher_pp",
            ]
        )
        for name, mask in [
            ("all", np.ones(len(test), dtype=bool)),
            ("absent_from_full_train_split", novel),
            ("present_in_full_train_split", ~novel),
        ]:
            base_pct = np.mean(np.array(base["per_prompt"])[mask]) * 100
            accuracy = table[:, :, mask].mean(-1) * 100
            diffs = accuracy[:, [1, 2, 2]] - accuracy[:, [0, 0, 1]]
            values = np.column_stack((accuracy, diffs))
            for seed, scores in zip(sorted(runs), values, strict=True):
                writer.writerow([name, mask.sum(), seed, base_pct, *scores])
            print(
                name,
                mask.sum(),
                "base",
                base_pct,
                "means",
                values.mean(0).round(3),
                "SD",
                values.std(0, ddof=1).round(3),
                "wins",
                (diffs > 0).sum(0),
            )


if __name__ == "__main__":
    analyze(Path(sys.argv[1]))
