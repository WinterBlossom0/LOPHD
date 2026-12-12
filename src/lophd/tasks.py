"""Fixed splits for short-answer tasks."""

import os
import random
import string
from pathlib import Path

import pyarrow as pa

SCIENCE = """Question: Which object gives off light?
A. rock
B. star
C. cloud
D. mirror
Answer: B
Question: What do plants absorb through their roots?
A. sunlight
B. oxygen only
C. water
D. soil
Answer: C
"""


def examples(task, split):
    root = {
        "svamp": "ChilleD___svamp",
        "gsm8k": "openai___gsm8k/main",
        "arc": "allenai___ai2_arc/ARC-Challenge",
    }[task]
    cache = Path(os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache/huggingface/datasets"))
    paths = list((cache / root).glob(f"**/*-{split}.arrow"))
    if len(paths) != 1:
        raise ValueError(
            f"Expected one {split} Arrow file under {cache / root}, found {len(paths)}"
        )
    data = pa.ipc.open_stream(paths[0]).read_all().to_pylist()
    if task == "svamp":
        return data
    result = []
    for i, row in enumerate(data):
        q = row["question"]
        if task == "gsm8k":
            answer = row["answer"].rsplit("#### ", 1)[1].strip().replace(",", "")
            assert str(int(answer)) == answer
            item = dict(task="gsm8k", ID=f"{split}-{i}", question_concat=q, Answer=answer)
        else:
            choices = row["choices"]
            labels = string.ascii_uppercase[: len(choices["text"])]
            answer = labels[choices["label"].index(row["answerKey"])]
            options = "".join(f"\n{k}. {v}" for k, v in zip(labels, choices["text"], strict=True))
            item = dict(ID=row["id"], question_concat=q + options, Answer=answer, prefix=SCIENCE)
        result.append(item)
    if split == "test":
        random.Random(217).shuffle(result)
        result = result[:300]
    return result
