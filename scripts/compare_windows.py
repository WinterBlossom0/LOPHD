"""Compare matched 80-update experiments, using each window's own OPHD baseline."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lophd.summarize import LABELS, read_runs

TASKS = {"arc": "ARC-Challenge", "gsm8k": "GSM8K", "svamp": "SVAMP"}


def compare_windows(root, windows):
    records = []
    series = {}
    for task, title in TASKS.items():
        reference = {}
        hashes = None
        for window in windows:
            folder = (
                root / f"window{window}_rank32" / task
                if window != 8
                else root / "results_rank32"
                if task == "svamp"
                else root / "full_rank32" / task
            )
            runs = read_runs(folder, task=task)
            legacy = task == "svamp" and window == 8
            if not legacy:
                manifest = json.loads((folder / "manifest.json").read_text())
                current = (manifest["train_sha256"], manifest["test_sha256"], manifest["probe_ids"])
                if hashes is not None and hashes != current:
                    raise ValueError(f"Unmatched data or probes in {folder}")
                hashes = current
            if sorted(runs) != list(range(1, 6)):
                raise ValueError(f"Missing paired seeds in {folder}")
            ids = json.loads((folder / "base.json").read_text())["ids"]
            for seed in sorted(runs):
                with (folder / f"{seed}-never.jsonl").open() as f:
                    cfg = json.loads(next(f))["config"]
                if cfg["window"] != window or cfg["levels"] * window != 80:
                    raise ValueError(f"Incorrect window or training budget in {folder}")
                match = (
                    ids,
                    cfg["train_ids"],
                    cfg["lr"],
                    cfg["layers"],
                    cfg["rank"],
                    cfg["objective"],
                    cfg["alpha"],
                    cfg["targets"],
                )
                if reference.setdefault(seed, match) != match:
                    raise ValueError(f"Unmatched seed {seed} in {folder}")
            for k, (key, label) in enumerate(LABELS.items()):
                histories = [runs[s][key][0] for s in sorted(runs)]
                scores = np.array([round(1200 * runs[s][key][1]) for s in sorted(runs)])
                if k == 0:
                    baseline = scores
                diff = (scores - baseline) / 12
                records.append(
                    dict(
                        task=title,
                        window=window,
                        method=label,
                        accuracy_pct=scores.mean() / 12,
                        delta_vs_OPHD_pp=diff.mean(),
                        paired_sd_pp=diff.std(ddof=1),
                        wins=int((diff > 0).sum()) if k else "",
                        ties=int((diff == 0).sum()) if k else "",
                        losses=int((diff < 0).sum()) if k else "",
                        teacher_entropy_before_final_sync=np.mean(
                            [h[-2]["teacher_entropy"] for h in histories]
                        ),
                        student_entropy=np.mean([h[-2]["student_entropy"] for h in histories]),
                        kl_before_final_sync=np.mean(
                            [h[-2]["kl_teacher_student"] for h in histories]
                        ),
                        environment="local" if window == 8 and task == "svamp" else "Lightning",
                    )
                )
                series[f"{task}-{window}-{key}"] = {
                    "correct": scores.tolist(),
                    "entropy": [
                        [
                            round(float(x), 5)
                            for x in np.mean(
                                [
                                    [row[role + "_entropy"] for row in history]
                                    for history in histories
                                ],
                                axis=0,
                            )
                        ]
                        for role in ("teacher", "student")
                    ],
                }
    with (root / "window_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: round(float(v), 5) if isinstance(v, np.floating) else v for k, v in row.items()}
            )

    page = root / "docs/index.html"
    html = page.read_text(encoding="utf-8")
    marker = '<script id="measurements" type="application/json">'
    start = html.index(marker) + len(marker)
    end = html.index("</script>", start)
    data = json.dumps(series, separators=(",", ":"), allow_nan=False)
    page.write_text(html[:start] + data + html[end:], encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    compare_windows(args.root, (8, 16, 40))
