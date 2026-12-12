"""Describe validation measurements without overriding the strict paired-run checks."""

import argparse
import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path


def audit(folder: Path):
    starts = {}
    durations = {}
    resumed = set()
    for line in (folder / "timing.log").read_text().splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "START":
            key = (fields[2], int(fields[3]), fields[4])
            if key in durations:
                raise ValueError(f"Repeated completed run {key}")
            if key in starts:
                resumed.add(key)
            starts[key] = float(fields[1])
        if fields[0] == "FINISH":
            path = Path(fields[2])
            seed, condition = path.stem.split("-")
            key = (path.parent.name, int(seed), condition)
            durations[key] = float(fields[1]) - starts[key]
    if not starts or starts.keys() != durations.keys():
        raise ValueError("Missing timing records")
    with (folder / "gpu.csv").open() as f:
        samples = [
            (
                datetime.strptime(row[0], "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone.utc)
                .timestamp(),
                float(row[1]),
                float(row[3]) * 2**20 / 1e9,
            )
            for row in csv.reader(f)
        ]
    with (folder / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "task",
                "seed",
                "condition",
                "seconds",
                "timing_last_attempt_only",
                "accuracy_pct",
                "valid_answer_pct",
                "mixed_groups_pct",
                "gpu_active_pct",
                "max_sampled_GB",
                "peak_allocated_GB",
                "peak_reserved_GB",
                "teacher_entropy_before_final_copy",
                "student_entropy",
                "max_first_level_norm_delta_vs_OPHD",
                "max_first_level_entropy_delta_vs_OPHD",
                "strict_first_level_match",
            ]
        )
        for task, seed in sorted({(t, s) for t, s, _ in starts}):
            for arm in ("never", "keep", "copy"):
                key = (task, seed, arm)
                rows = [
                    json.loads(line)
                    for line in (folder / task / f"{seed}-{arm}.jsonl").read_text().splitlines()
                ]
                if arm == "never":
                    reference = rows
                final = rows[-1]
                assert final["adapter_verified"] and len(final["per_prompt"]) == 300
                assert abs(statistics.mean(final["per_prompt"]) - final["accuracy"]) < 1e-8
                assert rows[0]["config"] == reference[0]["config"]
                config = rows[0]["config"]
                window = config["window"]
                stride = 2 * window + 1
                assert [r["phase"] for r in rows[2:-1]] == (
                    ["teacher"] * window + ["replay"] * window + ["boundary"]
                ) * config["levels"]
                for i in range(stride + 1, len(rows) - 1, stride):
                    assert rows[i]["student_entropy"] == rows[i - 1]["student_entropy"]
                    if arm != "never":
                        assert abs(rows[i]["kl_teacher_student"]) < 1e-6
                delta = {
                    k: max(
                        abs(x.get(k, 0) - y.get(k, 0))
                        for x, y in zip(
                            rows[1 : stride + 1], reference[1 : stride + 1], strict=True
                        )
                    )
                    for k in ("teacher_entropy", "student_entropy", "norm", "reward", "mixed")
                }
                active = [
                    (u, m)
                    for t, u, m in samples
                    if starts[key] <= t <= starts[key] + durations[key]
                ]
                writer.writerow(
                    [
                        task,
                        seed,
                        arm,
                        round(durations[key], 2),
                        key in resumed,
                        round(final["accuracy"] * 100, 3),
                        round(final["format_rate"] * 100, 3),
                        round(statistics.mean(r["mixed"] for r in rows if "mixed" in r) * 100, 2),
                        round(statistics.mean(u for u, _ in active), 2),
                        round(max(m for _, m in active), 3),
                        final["peak_allocated"] / 1e9,
                        final["peak_reserved"] / 1e9,
                        rows[-3]["teacher_entropy"],
                        rows[-3]["student_entropy"],
                        delta["norm"],
                        max(delta["teacher_entropy"], delta["student_entropy"]),
                        max(delta.values()) < 1e-5,
                    ]
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
