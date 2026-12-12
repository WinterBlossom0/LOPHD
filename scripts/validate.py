"""Remote validation on worst-case batches and six complete seed-1 runs."""

import gc
import json
import os
import statistics
import time
from argparse import Namespace
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from lophd import train
from lophd.objectives import group_advantage
from lophd.rollouts import EXAMPLES, load, sample
from lophd.runtime import configure_gpu
from lophd.tasks import examples
from lophd.updates import update


def stress_batch(tok, task):
    data = examples(task, "train") + examples(task, "test")
    # Measure each sequence without padding and stress all eight rows at maximum length.
    longest = max(
        data,
        key=lambda row: len(
            tok.encode(
                row.get("prefix", EXAMPLES) + "Question: " + row["question_concat"] + "\nAnswer:"
            )
        ),
    )
    return [longest] * 8


def bench(tok, base, rows, size):
    torch.manual_seed(901)
    t, s, ot, os = train.make_pair(Namespace(layers=4, lr=1e-4), base)
    torch.cuda.reset_peak_memory_stats()
    batch, resp, valid, generated, rewards, _ = sample(t, tok, rows, stress=True)
    # Synthetic alternating outcomes guarantee nonzero gradients even on a failed group.
    rewards[:, ::2] = 1
    rewards[:, 1::2] = 0
    data = (batch, resp, generated, valid, group_advantage(rewards).reshape(-1, 1))
    times = []
    for _ in range(4):
        torch.cuda.synchronize()
        start = time.monotonic()
        update(t, ot, *data, microbatch_size=size)
        update(s, os, *data, teacher=t, microbatch_size=size)
        torch.cuda.synchronize()
        times.append(time.monotonic() - start)
    return dict(
        prompts=size,
        prompt_tokens=batch.input_ids.size(1),
        answer_tokens=resp.size(1),
        median_s=statistics.median(times[1:]),
        timings=times,
        **train.memory(),
    )


def tune(model):
    tok, base = load(model)
    measurements = {}
    for task in ["arc", "gsm8k"]:
        rows = stress_batch(tok, task)
        trials = []
        for size in [1, 2, 4]:
            gc.collect()
            torch.cuda.empty_cache()
            try:
                result = bench(tok, base, rows, size)
            except torch.cuda.OutOfMemoryError:
                print("OOM during stress test", task, size, flush=True)
                break
            print("BENCH", task, result, flush=True)
            trials.append(result)
        measurements[task] = trials
    safe = {
        size: sum(
            trial["median_s"]
            for trials in measurements.values()
            for trial in trials
            if trial["prompts"] == size
        )
        for size in [1, 2, 4]
        if all(
            any(
                trial["prompts"] == size
                and trial["peak_allocated"] < 10_500_000_000
                and trial["peak_reserved"] <= 12_000_000_000
                for trial in trials
            )
            for trials in measurements.values()
        )
    }
    if not safe:
        raise RuntimeError("No tested size retained the required memory margin")
    size = min(safe, key=safe.get)
    Path("results/benchmark.json").write_text(
        json.dumps(dict(selected=size, measurements=measurements), indent=2)
    )
    return size


def main():
    configure_gpu()
    model = snapshot_download(
        "Qwen/Qwen3-0.6B-Base",
        revision="da87bfb608c14b7cf20ba1ce41287e8de496c0cd",
        allow_patterns=["*.json", "*.safetensors", "merges.txt"],
    )
    quick = os.getenv("LOPHD_PAIR_TEST") == "1"
    size = 2 if quick else tune(model)
    print("SELECTED", size, flush=True)
    for task in ["arc", "gsm8k"]:
        gc.collect()
        torch.cuda.empty_cache()
        train.main(
            [
                f"results/{task}",
                *(["--levels", "2", "--pilot"] if quick else []),
                "--model",
                model,
                "--seeds",
                "1",
                "--microbatch",
                str(size),
                "--task",
                task,
            ]
        )


if __name__ == "__main__":
    main()
