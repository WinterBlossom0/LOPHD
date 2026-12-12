"""Validate stored scores and answer order without loading a language model."""

from contextlib import nullcontext

import pytest
import torch

from lophd import train


@pytest.mark.parametrize("task", ["arc", "gsm8k"])
def test_answer_order_and_accuracy(monkeypatch, task):
    valid = "A" if task == "arc" else "42"
    data = [{"task": task, "question_concat": "A. Apple\nB. Ball", "ID": i} for i in range(9)]
    if task == "arc":
        for row in data:
            row["prefix"] = "demo"

    def fake_sample(model, tok, rows, group):
        answers = [[valid, valid, valid, f"invalid-{r['ID']}"] for r in rows]
        return torch.tensor([[1.0, 1.0, 1.0, 0.0]] * len(rows)), sum(answers, [])

    monkeypatch.setattr(train, "sample", fake_sample)
    monkeypatch.setattr(torch.random, "fork_rng", lambda devices: nullcontext())
    scores, rate, answers = train.evaluate(None, None, data)
    assert scores == [0.75] * len(data)
    assert rate == 0.75
    assert answers == [[valid, valid, valid, f"invalid-{i}"] for i in range(len(data))]
