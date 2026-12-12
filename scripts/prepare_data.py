"""Materialize pinned benchmark files from the Hugging Face Hub for CPU checks and staging."""

import argparse
import os
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

SOURCES = (
    (
        "ChilleD/SVAMP",
        "data",
        "ChilleD___svamp/default",
        "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef",
    ),
    (
        "allenai/ai2_arc",
        "ARC-Challenge",
        "allenai___ai2_arc/ARC-Challenge",
        "210d026faf9955653af8916fad021475a3f00453",
    ),
    ("openai/gsm8k", "main", "openai___gsm8k/main", "740312add88f781978c0658806c59bc2815b9866"),
)


def prepare(root, offline):
    for repo, config, folder, revision in SOURCES:
        for split in ("train", "test"):
            source = hf_hub_download(
                repo_id=repo,
                repo_type="dataset",
                revision=revision,
                filename=f"{config}/{split}-00000-of-00001.parquet",
                local_files_only=offline,
            )
            table = pq.read_table(source)
            target = (
                root / folder / "0.0.0" / revision / f"{repo.split('/')[-1].lower()}-{split}.arrow"
            )
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not pa.ipc.open_stream(target).read_all().equals(table):
                    raise ValueError(f"Cached rows differ from pinned data in {target}")
                continue
            pending = target.with_suffix(".tmp")
            with pa.ipc.new_stream(pending, table.schema) as writer:
                writer.write_table(table)
            pending.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    prepare(
        Path(os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache/huggingface/datasets")),
        args.offline,
    )
