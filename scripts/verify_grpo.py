"""Check the standalone policy against OPHD teacher traces and rescore its saved answers."""

import argparse
import csv
import json
import re
import statistics
from hashlib import sha256
from pathlib import Path

from lophd.tasks import examples


def verify_answers(final, test):
    answers = final["scored_answers"]
    if len(answers) != 300 or any(len(group) != 4 for group in answers):
        raise ValueError("Expected 300 groups of four answers")
    scores = []
    valid = 0
    for row, group in zip(test, answers, strict=True):
        pattern = r"[ \t]*" + re.escape(row["Answer"]) + r"[ \t]*\n?"
        scores.append(sum(bool(re.fullmatch(pattern, a)) for a in group) / 4)
        options = re.findall(r"^([A-Z])\. ", row["question_concat"], re.MULTILINE)
        for a in group:
            valid += (
                a.strip() in options
                if "prefix" in row
                else bool(re.fullmatch(r"-?[0-9]+", a.strip()))
            )
    if (
        scores != final["per_prompt"]
        or sum(scores) / 300 != final["accuracy"]
        or valid / 1200 != final["format_rate"]
    ):
        raise ValueError("Saved answers do not reproduce evaluation metrics")


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_task(folder, reference):
    task = folder.name
    test = examples(task, "test")
    base = json.loads((folder / "base.json").read_text())
    verify_answers(base, test)
    if base["ids"] != [r["ID"] for r in test]:
        raise ValueError(f"Evaluation order changed for {task}")
    meta = json.loads((folder / "manifest.json").read_text())
    prior = json.loads((reference / "manifest.json").read_text())
    if any(meta[k] != prior[k] for k in ("train_sha256", "test_sha256", "probe_ids")):
        raise ValueError(f"Dataset or probes changed for {task}")
    if len(list(folder.glob("*.jsonl"))) != 5 or any(folder.glob("*.partial")):
        raise ValueError("Expected five completed runs")
    for seed in range(1, 6):
        path = folder / f"{seed}-grpo.jsonl"
        rows = read(path)
        ref = read(reference / f"{seed}-never.jsonl")
        cfg, final = rows[0]["config"], rows[-1]
        if (
            cfg["objective"] != "GRPO"
            or cfg["steps"] != 80
            or cfg["pilot"]
            or any(r["seed"] != seed or r["condition"] != "grpo" for r in rows)
            or any(
                cfg[k] != ref[0]["config"][k]
                for k in (
                    "train_ids",
                    "task",
                    "lr",
                    "layers",
                    "alpha",
                    "rank",
                    "targets",
                    "microbatch",
                    "deterministic",
                )
            )
            or rows[1]["phase"] != "initial"
            or final["phase"] != "final"
            or not final["adapter_verified"]
        ):
            raise ValueError(f"Unmatched configuration in {path}")
        steps = rows[2:-1]
        if [(r["phase"], r["step"]) for r in steps] != [("grpo", i) for i in range(1, 81)]:
            raise ValueError(f"Wrong update schedule in {path}")
        teacher = [r for r in ref if r.get("phase") == "teacher"]
        matches = sum(
            all(r[k] == t[k] for k in ("step", "norm", "reward", "mixed"))
            and r["entropy"] == t["teacher_entropy"]
            for r, t in zip(steps, teacher, strict=True)
        )
        verify_answers(final, test)
        if sha256(path.with_suffix(".pt").read_bytes()).hexdigest() != final["adapter_sha256"]:
            raise ValueError(f"Invalid adapter in {path}")
        yield dict(
            task=task,
            seed=seed,
            accuracy_pct=100 * final["accuracy"],
            valid_answer_pct=100 * final["format_rate"],
            mean_training_reward=statistics.mean(r["reward"] for r in steps),
            initial_entropy=rows[1]["entropy"],
            final_entropy=steps[-1]["entropy"],
            matching_teacher_steps=matches,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    output = args.root / "grpo_rank32"
    records = []
    for task in ("arc", "gsm8k", "svamp"):
        rows = list(check_task(output / task, args.root / "window40_rank32" / task))
        print(
            task,
            statistics.mean(r["accuracy_pct"] for r in rows),
            sum(r["matching_teacher_steps"] for r in rows),
        )
        records.extend(rows)
    with (output / "training.csv").open("w", newline="") as f:
        keys = ["step", "reward", "entropy", "norm", "mixed"]
        writer = csv.writer(f)
        writer.writerow(["task", "seed", *keys])
        for record in records:
            task, seed = record["task"], record["seed"]
            for row in read(output / task / f"{seed}-grpo.jsonl")[2:-1]:
                writer.writerow([task, seed, *(row[k] for k in keys)])
    with (output / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
