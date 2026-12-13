"""Validate matched runs and plot entropy over all teacher and replay updates."""

import csv
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"never": "OPHD", "keep": "LOPHD · teacher memory", "copy": "LOPHD · student memory"}


def read_runs(folder, *, task=None, all_arms=True):
    """Validate a window folder. V+D folders hold only some arms: pass all_arms=False."""
    runs = {}
    configs = {}
    settings = None
    paths = sorted(folder.glob("*.jsonl"))
    if not paths or any(folder.glob("*.partial")):
        raise ValueError(f"Missing or incomplete experiment in {folder}")
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows or rows[-1].get("phase") != "final":
            raise ValueError(f"Incomplete run in {path}")
        config = rows[0]["config"]
        seed, condition = rows[0]["seed"], rows[0]["condition"]
        if condition not in LABELS or condition in runs.get(seed, {}):
            raise ValueError(f"Unknown or duplicate condition in {path}")
        common = {k: v for k, v in config.items() if k not in ("train_ids", "output")}
        if settings is not None and common != settings:
            raise ValueError(f"Inconsistent settings across seeds in {path}")
        settings = common
        if config.get("rank") != 32 or configs.setdefault(seed, config) != config:
            raise ValueError(f"Unmatched experiment settings in {path}")
        window = config["window"]
        stride = 2 * window + 1
        if config["pilot"]:
            raise ValueError(f"Pilot excluded from full evaluation in {path}")
        if task and config.get("task", "svamp") != task:
            raise ValueError(f"Unexpected dataset in {path}")
        if path.stem != f"{seed}-{condition}" or any(
            (r.get("seed"), r.get("condition")) != (seed, condition) for r in rows
        ):
            raise ValueError(f"Inconsistent run identity in {path}")
        steps = config["levels"] * window
        ids = config["train_ids"]
        if len(ids) != steps * 8 or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid training order in {path}")
        final = rows[-1]
        scores = final["per_prompt"]
        if (
            len(scores) != 300
            or any(x not in (0, 0.25, 0.5, 0.75, 1) for x in scores)
            or sum(scores) / 300 != final["accuracy"]
            or ("task" in config and final.get("adapter_verified") is not True)
        ):
            raise ValueError(f"Invalid full evaluation in {path}")
        expected = [("initial", 0)]
        for offset in range(0, steps, window):
            for phase in ("teacher", "replay"):
                expected.extend((phase, offset + i + 1) for i in range(window))
            expected.append(("boundary", offset + window))
        history = rows[1:-1]
        if [(r["phase"], r["step"]) for r in history] != expected:
            raise ValueError(f"Invalid phase or step sequence in {path}")
        for i in range(stride, len(history), stride):
            r = history[i]
            if r["student_entropy"] != history[i - 1]["student_entropy"] or (
                condition != "never"
                and (
                    not abs(r["kl_teacher_student"]) < 1e-6
                    or r["teacher_entropy"] != r["student_entropy"]
                )
            ):
                raise ValueError(f"Invalid synchronization in {path}")
        runs.setdefault(seed, {})[condition] = history, rows[-1]["accuracy"]
    if any(set(runs) != set(c["seeds"]) for c in configs.values()):
        raise ValueError("Missing or unexpected seeds")
    for seed, arms in runs.items():
        # V+D runs record the arms they ran (OPHD and teacher memory only).
        if set(arms) != set(configs[seed].get("arms", LABELS)) or "never" not in arms:
            raise ValueError(f"Missing condition for seed {seed}")
        if all_arms and set(arms) != set(LABELS):
            raise ValueError(
                f"{folder} has only {sorted(arms)}; summarize V+D runs with scripts/compare_windows.py"
            )
        for key in arms:
            for a, b in zip(arms["never"][0][:stride], arms[key][0][:stride], strict=True):
                for field in ("teacher_entropy", "student_entropy", "reward", "norm"):
                    if not abs(a.get(field, 0) - b.get(field, 0)) < 1e-5:
                        raise ValueError(f"Unmatched first level for {seed} {key} {field}")
        if {"keep", "copy"} <= set(arms) and (
            arms["keep"][0][stride + 1]["reward"] != arms["copy"][0][stride + 1]["reward"]
        ):
            raise ValueError(f"Unmatched first post-sync reward for {seed}")
    return runs


def summarize(folder):
    runs = read_runs(folder)
    config = json.loads(next(folder.glob("*.jsonl")).read_text().splitlines()[0])["config"]
    stride = 2 * config["window"] + 1
    with (folder / "accuracy.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "seed",
                "OPHD",
                "LOPHD_teacher_memory",
                "LOPHD_student_memory",
                "teacher_minus_OPHD",
                "student_minus_OPHD",
                "student_minus_teacher",
            ]
        )
        for seed, arms in runs.items():
            a, b, c = [arms[key][1] for key in LABELS]
            writer.writerow([seed, a, b, c, b - a, c - a, c - b])
    with (folder / "boundaries.csv").open("w") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "seed",
                "condition",
                "level",
                "teacher_before",
                "student",
                "kl_before",
                "teacher_after",
                "kl_after",
            ]
        )
        for seed, arms in runs.items():
            for key, (history, _) in arms.items():
                for i in range(stride, len(history), stride):
                    before, after = history[i - 1 : i + 1]
                    writer.writerow(
                        [
                            seed,
                            LABELS[key],
                            i // stride,
                            before["teacher_entropy"],
                            before["student_entropy"],
                            before["kl_teacher_student"],
                            after["teacher_entropy"],
                            after["kl_teacher_student"],
                        ]
                    )
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True, layout="constrained")
    for ax, (key, label) in zip(axes, LABELS.items(), strict=True):
        acc = [arms[key][1] for arms in runs.values()]
        print(
            key,
            acc,
            "mean",
            statistics.mean(acc),
            "sd",
            statistics.stdev(acc) if len(acc) > 1 else None,
        )
        for role, color in [("teacher", "#156399"), ("student", "#c44516")]:
            data = np.array(
                [[r[role + "_entropy"] for r in arms[key][0]] for arms in runs.values()]
            )
            x = np.arange(data.shape[1]) / stride
            ax.plot(x, data.T, color=color, alpha=0.15, lw=0.7)
            ax.plot(x, data.mean(0), color=color, lw=1.8, label=role.title())
        ax.set_title(label, fontsize=12)
        ax.set_xlabel("Level")
        ax.set_xlim(0, x[-1])
        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Next-token entropy (nats)")
    axes[0].legend(frameon=False)
    dataset = {"svamp": "SVAMP", "gsm8k": "GSM8K", "arc": "ARC-Challenge"}[
        config.get("task", "svamp")
    ]
    fig.suptitle(
        f"Qwen3-0.6B-Base on {dataset}   /   {len(runs)} paired seeds   /   16 fixed questions",
        fontsize=13,
    )
    fig.savefig(folder / "entropy.png", dpi=150)
    plt.close(fig)


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)


if __name__ == "__main__":
    main()
