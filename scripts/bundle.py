"""Stage the validation package using only source files and public benchmark splits."""

import argparse
import os
import tarfile
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svamp", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("/tmp/lophd-validation.tgz"))
    args = parser.parse_args()
    root = Path(os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache/huggingface/datasets"))
    with tarfile.open(args.output, "w:gz", dereference=True) as archive:
        for path in [
            *Path("src/lophd").glob("*.py"),
            Path("scripts/validate.py"),
            Path("scripts/validate.sh"),
            Path("pyproject.toml"),
        ]:
            archive.add(path)
        tasks = ["allenai___ai2_arc/ARC-Challenge", "openai___gsm8k/main"]
        if args.svamp:
            tasks.append("ChilleD___svamp")
        for task in tasks:
            for split in ["train", "test"]:
                (path,) = (root / task).glob(f"**/*-{split}.arrow")
                archive.add(path, arcname="data/" + str(path.relative_to(root)))
