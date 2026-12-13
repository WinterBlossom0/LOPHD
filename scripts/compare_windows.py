"""Compare matched 80-update experiments, using each window's own OPHD baseline.

Also reads the standalone GRPO run and, when present, the on-policy distillation (OPD)
baselines that learn from the finished GRPO teacher and the OPHD (V+D) runs.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lophd.summarize import LABELS, read_runs

TASKS = {"arc": "ARC-Challenge", "gsm8k": "GSM8K", "svamp": "SVAMP"}
BASELINES = {"grpo": "GRPO only", "opd": "OPD", "opd-d": "OPD with OPHD score"}
OBJECTIVES = {"grpo": "GRPO", "opd": "KL", "opd-d": "D"}
VALID = (0, 0.25, 0.5, 0.75, 1)
VD_WINDOWS = (8, 40)
VD_LABELS = {"never": "OPHD (V+D)", "keep": "LOPHD teacher memory (V+D)"}
T_975_DF4 = 2.776


def read_vd(folder, task, window, ids, reference, hashes, grpo):
    """Validate the OPHD (V+D) runs of one window; their teacher must equal the GRPO run."""
    runs = read_runs(folder, task=task, all_arms=False)
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest["train_sha256"], manifest["test_sha256"], manifest["probe_ids"]) != hashes:
        raise ValueError(f"Unmatched data or probes in {folder}")
    if json.loads((folder / "base.json").read_text())["ids"] != ids or sorted(runs) != [
        1,
        2,
        3,
        4,
        5,
    ]:
        raise ValueError(f"Unpaired V+D runs in {folder}")
    for seed, arms in runs.items():
        if set(arms) != set(VD_LABELS):
            raise ValueError(f"Unexpected V+D arms in {folder}")
        with (folder / f"{seed}-never.jsonl").open() as f:
            cfg = json.loads(next(f))["config"]
        if cfg["window"] != window or cfg["levels"] * window != 80:
            raise ValueError(f"Incorrect window or training budget in {folder}")
        match = (ids, cfg["train_ids"], cfg["lr"], cfg["layers"], cfg["rank"], cfg["alpha"])
        if cfg["objective"] != "VD" or match != reference[seed][:5] + reference[seed][6:7]:
            raise ValueError(f"V+D seed {seed} in {folder} is not paired with the window runs")
        log = grpo / f"{seed}-grpo.jsonl"
        if log.exists():
            teacher = [
                (r["reward"], r["norm"]) for r in arms["never"][0] if r["phase"] == "teacher"
            ]
            rows = [json.loads(line) for line in log.read_text().splitlines()]
            if teacher != [(r["reward"], r["norm"]) for r in rows if r.get("phase") == "grpo"]:
                raise ValueError(f"V+D teacher in {folder} differs from the GRPO run {seed}")
    return runs


def paired(a, b):
    diff = (np.array(a) - np.array(b)) / 12
    half = T_975_DF4 * diff.std(ddof=1) / np.sqrt(len(diff))
    return diff.mean(), diff.mean() - half, diff.mean() + half, int((diff > 0).sum())


def read_baseline(folder, condition, seed, ids, reference, hashes):
    """Validate one GRPO or OPD run against the matched window runs and return its score."""
    path = folder / f"{seed}-{condition}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    cfg, final = rows[0]["config"], rows[-1]
    phase = "grpo" if condition == "grpo" else "student"
    if (
        cfg["pilot"]
        or cfg["objective"] != OBJECTIVES[condition]
        or any((r.get("seed"), r.get("condition")) != (seed, condition) for r in rows)
        or [(r["phase"], r["step"]) for r in rows[1:-1]]
        != [("initial", 0)] + [(phase, i) for i in range(1, 81)]
        or final["phase"] != "final"
        or final.get("adapter_verified") is not True
        or len(final["per_prompt"]) != 300
        or any(x not in VALID for x in final["per_prompt"])
        or sum(final["per_prompt"]) / 300 != final["accuracy"]
    ):
        raise ValueError(f"Invalid baseline run in {path}")
    match = (ids, cfg["train_ids"], cfg["lr"], cfg["layers"], cfg["rank"], cfg["alpha"])
    if (
        match != reference[seed][:5] + reference[seed][6:7]
        or json.loads((folder / "base.json").read_text())["ids"] != ids
    ):
        raise ValueError(f"Baseline {path} is not paired with the window runs")
    manifest = json.loads((folder / "manifest.json").read_text())
    if (manifest["train_sha256"], manifest["test_sha256"], manifest["probe_ids"]) != hashes:
        raise ValueError(f"Unmatched data or probes in {folder}")
    if condition != "grpo":
        # Training already checked the teacher; recheck when the full GRPO logs are present.
        teacher = folder.parents[1] / "grpo_rank32" / folder.name / f"{seed}-grpo.jsonl"
        last = json.loads(teacher.read_text().splitlines()[-1]) if teacher.exists() else None
        if last is not None and cfg["teacher_sha256"] != last["adapter_sha256"]:
            raise ValueError(f"OPD teacher in {path} is not the saved GRPO run")
    return round(1200 * final["accuracy"]), rows[1:-1]


def compare_windows(root, windows):
    records = []
    series = {}
    per_window, extra, vd_rows = {}, [], []
    for task, title in TASKS.items():
        reference = {}
        hashes = None
        for window in windows:
            folder = root / f"window{window}_rank32" / task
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
            ophd = {s: round(1200 * runs[s]["never"][1]) for s in runs}
            per_window.setdefault(task, {})[window] = ophd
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
        for condition, label in BASELINES.items():
            folder = root / ("grpo_rank32" if condition == "grpo" else "opd_rank32") / task
            if condition != "grpo" and not folder.exists():
                continue
            if condition == "grpo" and not (folder / "1-grpo.jsonl").exists():
                # A clean clone keeps only the per-seed summary; full logs stay with the runs.
                with (folder.parent / "scores.csv").open() as f:
                    rows = {int(r["seed"]): r for r in csv.DictReader(f) if r["task"] == task}
                scores = [round(12 * float(rows[s]["accuracy_pct"])) for s in range(1, 6)]
                histories = None
            else:
                scores, histories = zip(
                    *(
                        read_baseline(folder, condition, s, ids, reference, hashes)
                        for s in range(1, 6)
                    ),
                    strict=True,
                )
            entry = {"correct": list(scores)}
            if condition != "grpo":
                entry["entropy"] = [
                    [
                        round(float(x), 5)
                        for x in np.mean([[r[role + "_entropy"] for r in h] for h in histories], 0)
                    ]
                    for role in ("teacher", "student")
                ]
            series[f"{task}-{condition}"] = entry
            for window, ophd in per_window[task].items():
                diff = (np.array(scores) - np.array([ophd[s] for s in range(1, 6)])) / 12
                extra.append(
                    dict(
                        task=title,
                        method=label,
                        accuracy_pct=np.mean(scores) / 12,
                        vs_OPHD_window=window,
                        OPHD_minus_method_pp=-diff.mean(),
                        paired_sd_pp=diff.std(ddof=1),
                        OPHD_wins=int((diff < 0).sum()),
                        ties=int((diff == 0).sum()),
                        method_wins=int((diff > 0).sum()),
                    )
                )
        for window in VD_WINDOWS:
            folder = root / f"vd_window{window}_rank32" / task
            if not folder.exists():
                continue
            runs = read_vd(
                folder, task, window, ids, reference, hashes, root / "grpo_rank32" / task
            )
            others = {
                "OPHD (D)": [per_window[task][window][s] for s in range(1, 6)],
                "GRPO only": series[f"{task}-grpo"]["correct"],
                "OPD": series[f"{task}-opd"]["correct"],
            }
            for key, label in VD_LABELS.items():
                scores = [round(1200 * runs[s][key][1]) for s in range(1, 6)]
                histories = [runs[s][key][0] for s in range(1, 6)]
                series[f"{task}-vd{window}-{key}"] = {
                    "correct": scores,
                    "entropy": [
                        [
                            round(float(x), 5)
                            for x in np.mean(
                                [[r[role + "_entropy"] for r in h] for h in histories], 0
                            )
                        ]
                        for role in ("teacher", "student")
                    ],
                }
                if key == "keep":
                    others = {"OPHD (V+D)": series[f"{task}-vd{window}-never"]["correct"]}
                for other, base in others.items():
                    mean, lo, hi, wins = paired(scores, base)
                    vd_rows.append(
                        dict(
                            task=title,
                            window=window,
                            method=label,
                            accuracy_pct=np.mean(scores) / 12,
                            compared_with=other,
                            difference_pp=mean,
                            ci95_low=lo,
                            ci95_high=hi,
                            method_higher_seeds=wins,
                            environment_differs=task == "svamp"
                            and window == 8
                            and other == "OPHD (D)",
                        )
                    )
    with (root / "window_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        for row in records:
            writer.writerow(
                {k: round(float(v), 5) if isinstance(v, np.floating) else v for k, v in row.items()}
            )

    with (root / "baseline_comparison.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=extra[0], lineterminator="\n")
        writer.writeheader()
        for row in extra:
            writer.writerow(
                {k: round(float(v), 5) if isinstance(v, np.floating) else v for k, v in row.items()}
            )

    if vd_rows:
        with (root / "vd_comparison.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=vd_rows[0], lineterminator="\n")
            writer.writeheader()
            for row in vd_rows:
                writer.writerow(
                    {
                        k: round(float(v), 5) if isinstance(v, np.floating) else v
                        for k, v in row.items()
                    }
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
