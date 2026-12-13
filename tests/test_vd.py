"""OPHD (V+D): the replay score adds the GRPO outcome to the clipped token score (CPU only)."""

import copy
from argparse import Namespace

import pytest
import torch
from transformers import BatchEncoding

from lophd import train
from lophd.objectives import hindsight, policy_loss
from lophd.rollouts import log_probs
from lophd.updates import update
from tests.test_updates import TinyModel


def test_vd_update_matches_full_batch():
    batch = BatchEncoding(
        {
            "input_ids": torch.tensor([[0, 1], [2, 3], [1, 4]]),
            "attention_mask": torch.tensor([[0, 1], [1, 1], [1, 1]]),
        }
    )
    response = torch.arange(18).reshape(6, 3) % 5
    valid = torch.arange(3) < torch.tensor([1, 1, 2, 3, 1, 3])[:, None]
    outcome = torch.tensor([[1.0], [-1.0], [-0.5], [0.5], [0.0], [-1.0]])
    initial, teacher = TinyModel(), TinyModel()
    with torch.no_grad():
        teacher.table[:, 0].add_(0.01)
        teacher.table[:, 1].sub_(0.002)
    reference = copy.deepcopy(initial)
    current = log_probs(reference, batch, response)
    # The generating teacher differs from the student, so the ratio clip is exercised.
    generated = current.detach() + torch.tensor([0.0, -0.5, 0.5])
    frozen = log_probs(teacher, batch, response).detach()
    advantage = hindsight(current, frozen, outcome)
    # V+D keeps the outcome's sign and only rescales it by at most a factor of two.
    assert torch.all(advantage * outcome >= 0)
    assert torch.all(advantage.abs() <= 2 * outcome.abs() + 1e-6)
    assert not torch.equal(advantage, hindsight(current, frozen))
    policy_loss(current, generated, advantage, valid).backward()
    norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    for size in (1, 2, 4):
        model = copy.deepcopy(initial)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        actual = update(
            model,
            opt,
            batch,
            response,
            generated,
            valid,
            outcome,
            teacher,
            microbatch_size=size,
            objective="VD",
        )
        assert actual == pytest.approx(norm.item(), abs=1e-6)
        torch.testing.assert_close(model.table, reference.table)
        assert teacher.table.grad is None


@pytest.mark.parametrize(
    "extra",
    [
        ["--vd", "--grpo"],
        ["--vd", "--opd", "teachers"],
        ["--arms", "keep"],
        ["--arms", "never", "never"],
    ],
)
def test_cli_rejects_bad_vd_options(monkeypatch, extra):
    monkeypatch.setattr(train, "require_worker", lambda: None)
    with pytest.raises(SystemExit):
        train.main(["out", "--model", "m", *extra])


@pytest.mark.parametrize("vd,objective", [(False, "D"), (True, "VD")])
def test_window_run_uses_objective(tmp_path, monkeypatch, vd, objective):
    args = Namespace(
        output=tmp_path,
        model="fixture",
        opd=None,
        grpo=False,
        window=8,
        levels=2,
        steps=16,
        microbatch=2,
        recover=False,
        pilot=True,
        task="arc",
        lr=1e-4,
        layers=4,
        vd=vd,
        arms=["never", "keep"],
        objective=objective,
    )
    monkeypatch.setattr(train, "require_worker", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr(train, "memory", lambda: {})
    monkeypatch.setattr(
        train,
        "make_pair",
        lambda *_: (torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), None, None),
    )
    monkeypatch.setattr(train, "probe_logits", lambda m, _: torch.zeros(2, 2))
    monkeypatch.setattr(train, "evaluate", lambda *_: ([0.25] * 32, 1.0, [["A"] * 4] * 32))
    monkeypatch.setattr(train, "synchronize", lambda *_: None)
    outcome = torch.ones(8, 1)
    monkeypatch.setattr(
        train,
        "grpo_step",
        lambda *_: (("b", "r", "g", "v", outcome), dict(reward=0.25, norm=1.0, mixed=1.0)),
    )
    seen = []

    def fake_update(model, opt, batch, response, generated, valid, out, **kw):
        assert out is outcome and kw["teacher"] is not model
        seen.append(kw["objective"])
        return 1.0

    monkeypatch.setattr(train, "update", fake_update)
    train.run(args, None, None, [dict(ID=i) for i in range(128)], None, None, 1, "never")
    assert seen == [objective] * 16
    rows = (tmp_path / "1-never.jsonl").read_text().splitlines()
    assert f'"objective": "{objective}"' in rows[0]


def write_window_run(folder, arm, arms):
    import json

    config = dict(window=8, levels=10, seeds=[1], rank=32, pilot=False, train_ids=list(range(640)))
    if arms is not None:
        config["arms"] = arms
    rows = [dict(config=config), dict(phase="initial", step=0)]
    for level in range(10):
        for phase in ("teacher", "replay"):
            rows += [
                dict(phase=phase, step=level * 8 + i + 1, norm=1, reward=0.25, student_entropy=1)
                for i in range(8)
            ]
        rows.append(
            dict(
                phase="boundary",
                step=(level + 1) * 8,
                student_entropy=1,
                teacher_entropy=1,
                kl_teacher_student=0,
            )
        )
    rows.append(dict(phase="final", accuracy=0, per_prompt=[0] * 300))
    (folder / f"1-{arm}.jsonl").write_text(
        "\n".join(json.dumps(dict(r, seed=1, condition=arm)) for r in rows)
    )


def test_read_runs_accepts_recorded_arm_subset(tmp_path):
    from lophd.summarize import read_runs

    for arm in ("never", "keep"):
        write_window_run(tmp_path, arm, ["never", "keep"])
    assert set(read_runs(tmp_path, all_arms=False)[1]) == {"never", "keep"}
    # Tools that need all three arms get a clear error instead of a KeyError.
    with pytest.raises(ValueError, match="compare_windows"):
        read_runs(tmp_path)
    # Without a recorded arm list, all three arms are still required.
    for arm in ("never", "keep"):
        write_window_run(tmp_path, arm, None)
    with pytest.raises(ValueError, match="Missing condition"):
        read_runs(tmp_path)
