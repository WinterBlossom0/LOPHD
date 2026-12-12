"""Exercise the training schedule and recovery with simulated updates only."""

import json
from argparse import Namespace

import pytest
import torch

from lophd import train


def test_standalone_resume(tmp_path, monkeypatch):
    args = Namespace(
        output=tmp_path,
        model="fixture",
        steps=80,
        window=None,
        levels=None,
        microbatch=2,
        recover=True,
        pilot=False,
        task="arc",
    )
    monkeypatch.setattr(train, "require_worker", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(train, "memory", lambda: {})
    monkeypatch.setattr(train, "make_policy", lambda *_: torch.nn.Linear(2, 2))
    monkeypatch.setattr(train, "make_optimizer", lambda _, m: torch.optim.AdamW(m.parameters()))
    monkeypatch.setattr(train, "probe_logits", lambda m, _: m.weight.detach())
    monkeypatch.setattr(train, "evaluate", lambda *_: ([0.25] * 300, 1.0, [["A"] * 4] * 300))
    monkeypatch.setattr(train, "make_pair", lambda *_: pytest.fail("created student"))
    monkeypatch.setattr(train, "synchronize", lambda *_: pytest.fail("synchronized"))
    calls = []

    def simulate(policy, opt, tok, chunk, size):
        assert len(chunk) == 8 and size == 2
        calls.append([r["ID"] for r in chunk])
        if len(calls) == 11:
            raise InterruptedError
        return None, dict(reward=0.25, norm=1.0, mixed=1.0)

    monkeypatch.setattr(train, "grpo_step", simulate)
    inputs = (args, None, None, [dict(ID=i) for i in range(640)], None, None, 1, "grpo")
    with pytest.raises(InterruptedError):
        train.run(*inputs)
    train.run(*inputs)
    assert calls[8:11] == calls[11:14]
    rows = [json.loads(line) for line in (tmp_path / "1-grpo.jsonl").read_text().splitlines()]
    assert rows[0]["config"]["objective"] == "GRPO"
    assert rows[0]["config"]["train_ids"] == sum(calls[:8] + calls[11:], [])
    assert [(r["phase"], r["step"]) for r in rows[2:-1]] == [("grpo", i) for i in range(1, 81)]
    assert rows[-1]["adapter_verified"] and len(calls) == 83
    train.run(*inputs)
    assert len(calls) == 83


def test_grpo_step_uses_reward_only(monkeypatch):
    rewards = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    monkeypatch.setattr(
        train, "sample", lambda *_: ("batch", "answer", "mask", "logp", rewards, [])
    )

    def check(model, opt, batch, response, generated, valid, outcome, *, microbatch_size):
        assert (generated, valid) == ("logp", "mask")
        torch.testing.assert_close(outcome.flatten(), torch.tensor([1.0, -1.0, 0.0, 0.0]))
        return 0.5

    monkeypatch.setattr(train, "update", check)
    _, metrics = train.grpo_step(None, None, None, None, 2)
    assert metrics["reward"] == 0.25 and metrics["mixed"] == 0.5
