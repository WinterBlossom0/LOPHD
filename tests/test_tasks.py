import os
import unittest
from pathlib import Path

import pytest

from lophd.tasks import examples


@pytest.mark.integration
class TestSplits(unittest.TestCase):
    def test_format(self):
        cache = Path(
            os.environ.get("HF_DATASETS_CACHE", Path.home() / ".cache/huggingface/datasets")
        )
        if not any(
            (cache / key).exists()
            for key in ("ChilleD___svamp", "openai___gsm8k", "allenai___ai2_arc")
        ):
            self.skipTest("Prepare benchmark splits with python scripts/prepare_data.py")
        for task in ("arc", "gsm8k", "svamp"):
            train, test = examples(task, "train"), examples(task, "test")
            self.assertEqual(len(test), 300)
            self.assertEqual(test, examples(task, "test"))
            for key in ("ID", "question_concat"):
                self.assertFalse({r[key] for r in train} & {r[key] for r in test})
            for r in train + test:
                if task == "arc":
                    self.assertIn("\n" + r["Answer"] + ". ", r["question_concat"])
                else:
                    self.assertLessEqual(len(r["Answer"]) + 2, 12)
