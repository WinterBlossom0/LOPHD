"""On-policy distillation baselines: objective, schedule, recovery and teacher checks on CPU."""

import copy
import json
from argparse import Namespace
from hashlib import sha256

import pytest
import torch
from transformers import BatchEncoding

from lophd import train
from lophd.objectives import policy_loss, reverse_kl
from lophd.rollouts import log_probs
from lophd.updates import update
from tests.test_updates import TinyModel


def test_reverse_kl_update_matches_full_batch():
    batch = BatchEncoding(
        {
            "input_ids": torch.tensor([[0, 1], [2, 3]]),
            "attention_mask": torch.tensor([[1, 1], [1, 1]]),
        }
    )
    response = torch.arange(12).reshape(4, 3) % 5
    valid = torch.arange(3) < torch.tensor([3, 2, 3, 1])[:, None]
    initial, teacher = TinyModel(), TinyModel()
    with torch.no_grad():
        teacher.table.mul_(1.5)
    reference = copy.deepcopy(initial)
    current = log_probs(reference, batch, response)
    frozen = log_probs(teacher, batch, response).detach()
    advantage = reverse_kl(current, frozen)
    # Unclipped: the score is the raw log-probability gap, far beyond the OPHD clip of 0.005.
    torch.testing.assert_close(advantage, (frozen - current).detach())
    assert advantage.abs().max() > 0.005 and not advantage.requires_grad
    policy_loss(current, current.detach(), advantage, valid).backward()
    norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    torch.optim.SGD(reference.parameters(), lr=0.1).step()
    for size in (1, 2):
        model = copy.deepcopy(initial)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        generated = log_probs(model, batch, response).detach()
        actual = update(
            model,
            opt,
            batch,
            response,
            generated,
            valid,
            None,
            teacher,
            microbatch_size=size,
            objective="KL",
        )
        assert actual == pytest.approx(norm.item(), abs=1e-6)
        torch.testing.assert_close(model.table, reference.table)
        assert teacher.table.grad is None


def test_update_rejects_unknown_objective():
    with pytest.raises(ValueError):
        update(None, None, None, None, None, None, None, objective="JSD")


def args_for(tmp_path):
    return Namespace(
        output=tmp_path,
        model="fixture",
        opd=tmp_path / "teachers",
        steps=80,
        window=None,
        levels=None,
        microbatch=2,
        recover=True,
        pilot=False,
        task="arc",
        lr=1e-4,
        layers=4,
    )


@pytest.mark.parametrize("condition,objective", [("opd", "KL"), ("opd-d", "D")])
def test_opd_resume(tmp_path, monkeypatch, condition, objective):
    args = args_for(tmp_path)
    monkeypatch.setattr(train, "require_worker", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(train, "memory", lambda: {})
    monkeypatch.setattr(
        train,
        "make_pair",
        lambda *_: (torch.nn.Linear(2, 2), torch.nn.Linear(2, 2), None, None),
    )
    monkeypatch.setattr(train, "make_policy", lambda *_: pytest.fail("created a GRPO policy"))
    monkeypatch.setattr(train, "probe_logits", lambda m, _: m.weight.detach())
    monkeypatch.setattr(train, "evaluate", lambda *_: ([0.25] * 300, 1.0, [["A"] * 4] * 300))
    monkeypatch.setattr(train, "synchronize", lambda *_: pytest.fail("synchronized"))
    monkeypatch.setattr(train, "grpo_step", lambda *_: pytest.fail("trained the teacher"))
    monkeypatch.setattr(train, "verify_adapter", lambda *_: None)
    loads, teachers = [], []

    def fake_teacher(folder, seed, teacher, probe, config):
        loads.append((folder, seed, len(config["train_ids"])))
        teachers.append(teacher)
        return torch.ones(2, 2), "teacher-digest"

    monkeypatch.setattr(train, "load_teacher", fake_teacher)
    calls = []

    def simulate(student, opt, teacher, tok, chunk, size, kind):
        assert len(chunk) == 8 and size == 2 and kind == objective and opt is None
        assert teacher is teachers[-1] and student is not teacher
        calls.append([r["ID"] for r in chunk])
        if len(calls) == 11:
            raise InterruptedError
        return dict(reward=0.25, norm=1.0, generation_s=0.0, update_s=0.0)

    monkeypatch.setattr(train, "opd_step", simulate)
    monkeypatch.setattr(
        train, "save_level", lambda path, pair, level, log: path.write_text(json.dumps(level))
    )

    def restore(path, pair, seed, arm, config):
        level = json.loads(path.read_text())
        history = "".join(
            line + "\n"
            for line in (tmp_path / f"1-{condition}.jsonl.partial")
            .read_text()
            .splitlines()[: 2 + level]
        )
        # The real restore_level rejects a checkpoint whose saved config differs.
        if json.loads(history.splitlines()[0])["config"] != config:
            raise ValueError("Checkpoint does not match the requested run")
        return level, history, 0.0

    monkeypatch.setattr(train, "restore_level", restore)
    inputs = (args, None, None, [dict(ID=i) for i in range(640)], None, None, 1, condition)
    with pytest.raises(InterruptedError):
        train.run(*inputs)
    # A spot restart unpacks the same teachers into a new temporary folder.
    moved = copy.copy(args)
    moved.opd = tmp_path / "restart" / "teachers"
    train.run(moved, *inputs[1:])
    assert calls[8:11] == calls[11:14]
    assert loads == [(args.opd, 1, 640), (moved.opd, 1, 640)]
    # The finished run is recognised and skipped after yet another restart.
    train.run(*inputs)
    assert len(calls) == 83
    rows = [
        json.loads(line) for line in (tmp_path / f"1-{condition}.jsonl").read_text().splitlines()
    ]
    assert rows[0]["config"]["objective"] == objective
    assert rows[0]["config"]["teacher_sha256"] == "teacher-digest"
    assert rows[0]["config"]["opd"] == "teachers"
    assert rows[0]["config"]["train_ids"] == sum(calls[:8] + calls[11:], [])
    assert [(r["phase"], r["step"]) for r in rows[2:-1]] == [("student", i) for i in range(1, 81)]
    assert {"teacher_entropy", "student_entropy", "kl_teacher_student"} <= rows[5].keys()
    assert rows[-1]["phase"] == "final" and len(calls) == 83


def write_teacher(folder, seed, model, config, entropy=0.5, tamper=False, condition="grpo"):
    folder.mkdir(exist_ok=True)
    state = {k: v.detach().clone() for k, v in model.named_parameters()}
    path = folder / f"{seed}-grpo.pt"
    torch.save(state, path)
    digest = sha256(path.read_bytes()).hexdigest()
    rows = [
        dict(condition=condition, config=config | dict(objective="GRPO")),
        dict(step=0, phase="initial", entropy=1.0),
        dict(step=80, phase="grpo", entropy=entropy),
        dict(phase="final", adapter_verified=True, adapter_sha256="0" * 64 if tamper else digest),
    ]
    (folder / f"{seed}-grpo.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return digest


def test_load_teacher_checks(tmp_path, monkeypatch):
    config = dict(task="arc", lr=1e-4, layers=4, rank=32, steps=80, train_ids=list(range(640)))
    source = torch.nn.Linear(2, 2)
    monkeypatch.setattr(train, "probe_logits", lambda m, _: m.weight.detach())
    monkeypatch.setattr(train, "entropy", lambda logits: 0.5)
    folder = tmp_path / "teachers"
    digest = write_teacher(folder, 1, source, config)
    teacher = torch.nn.Linear(2, 2)
    t_probe, found = train.load_teacher(folder, 1, teacher, None, config)
    assert found == digest
    torch.testing.assert_close(teacher.weight, source.weight)
    torch.testing.assert_close(t_probe, source.weight)

    write_teacher(folder, 2, source, config, tamper=True)
    with pytest.raises(ValueError, match="checkpoint"):
        train.load_teacher(folder, 2, torch.nn.Linear(2, 2), None, config)
    write_teacher(folder, 3, source, config, entropy=0.7)
    with pytest.raises(ValueError, match="entropy"):
        train.load_teacher(folder, 3, torch.nn.Linear(2, 2), None, config)
    write_teacher(folder, 4, source, config, condition="opd")
    with pytest.raises(ValueError, match="standalone GRPO"):
        train.load_teacher(folder, 4, torch.nn.Linear(2, 2), None, config)
    shuffled = config | dict(train_ids=list(reversed(range(640))))
    with pytest.raises(ValueError, match="train_ids"):
        train.load_teacher(folder, 1, torch.nn.Linear(2, 2), None, shuffled)


def test_opd_step_ignores_rewards(monkeypatch):
    rewards = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    monkeypatch.setattr(
        train, "sample", lambda *_: ("batch", "answer", "mask", "logp", rewards, [])
    )

    def check(model, opt, batch, response, generated, valid, outcome, teacher, **kw):
        assert outcome is None and teacher == "teacher" and kw["objective"] == "KL"
        assert (generated, valid, kw["microbatch_size"]) == ("logp", "mask", 2)
        return 0.5

    monkeypatch.setattr(train, "update", check)
    metrics = train.opd_step("student", None, "teacher", None, None, 2, "KL")
    assert metrics["reward"] == 0.25 and metrics["norm"] == 0.5


def test_cli_rejects_mixed_modes(monkeypatch):
    monkeypatch.setattr(train, "require_worker", lambda: None)
    with pytest.raises(SystemExit):
        train.main(["out", "--model", "m", "--grpo", "--opd", "teachers"])
    with pytest.raises(SystemExit):
        train.main(["out", "--model", "m", "--opd", "teachers", "--window", "8"])


def test_recovery_roundtrip_for_opd(tmp_path):
    from lophd.recovery import restore_level, save_level

    config = dict(steps=80, levels=None, window=None)
    student = torch.nn.Linear(2, 2)
    opt = torch.optim.AdamW(student.parameters())
    student(torch.ones(1, 2)).sum().backward()
    opt.step()
    rows = [dict(seed=1, condition="opd", config=config), dict(seed=1, condition="opd", step=0)]
    rows += [dict(seed=1, condition="opd", phase="student", step=i, seconds=i) for i in range(1, 9)]
    log = tmp_path / "log"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    save_level(tmp_path / "state", (student, opt), 8, log)
    fresh = torch.nn.Linear(2, 2)
    fresh_opt = torch.optim.AdamW(fresh.parameters())
    level, history, seconds = restore_level(
        tmp_path / "state", (fresh, fresh_opt), 1, "opd", config
    )
    assert (level, seconds, history) == (8, 8, log.read_text())
    torch.testing.assert_close(fresh.weight, student.weight)
    assert fresh_opt.state_dict()["state"][0]["step"] == 1
    with pytest.raises(ValueError):
        restore_level(tmp_path / "state", (fresh, fresh_opt), 1, "opd-d", config)
