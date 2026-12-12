import json

import pytest

from lophd.summarize import read_runs


@pytest.mark.parametrize("text", ["", '{"phase": "initial"}', "\0" * 15])
def test_incomplete_run_rejected(tmp_path, text):
    (tmp_path / "run.jsonl").write_text(text)
    with pytest.raises(ValueError):
        read_runs(tmp_path)


def test_unfinished_write_rejected(tmp_path):
    (tmp_path / "run.jsonl.partial").write_text(json.dumps({"phase": "initial"}))
    with pytest.raises(ValueError, match="incomplete"):
        read_runs(tmp_path)


def test_mismatched_first_level_stops():
    from lophd.train import check_pair

    record = {"phase": "teacher", "step": 1, "norm": 0.5, "reward": 0.25}
    reference = {("teacher", 1): record}
    check_pair(reference, record)
    with pytest.raises(ValueError, match="Unmatched first level"):
        check_pair(reference, record | {"norm": 0.5001})


@pytest.mark.parametrize("window,levels", [(8, 10), (16, 5), (40, 2)])
def test_window_pairing_includes_last_replay(tmp_path, window, levels):
    config = dict(
        window=window,
        levels=levels,
        seeds=[1],
        rank=32,
        pilot=False,
        train_ids=list(range(window * levels * 8)),
    )
    for arm in ("never", "keep", "copy"):
        rows = [dict(config=config, condition=arm, seed=1), dict(phase="initial", step=0)]
        for level in range(levels):
            for phase in ("teacher", "replay"):
                for i in range(window):
                    rows.append(
                        dict(
                            phase=phase,
                            step=level * window + i + 1,
                            norm=1,
                            reward=0.25,
                            student_entropy=1,
                        )
                    )
            rows.append(
                dict(
                    phase="boundary",
                    step=(level + 1) * window,
                    student_entropy=1,
                    teacher_entropy=1,
                    kl_teacher_student=0,
                )
            )
        rows.append(dict(phase="final", accuracy=0, per_prompt=[0] * 300))
        path = tmp_path / f"1-{arm}.jsonl"
        path.write_text("\n".join(json.dumps(dict(r, seed=1, condition=arm)) for r in rows))
    assert len(read_runs(tmp_path)[1]["never"][0]) == 1 + levels * (2 * window + 1)
    rows[1 + 2 * window]["norm"] = 2
    path.write_text("\n".join(json.dumps(dict(r, seed=1, condition=arm)) for r in rows))
    with pytest.raises(ValueError, match="Unmatched first level"):
        read_runs(tmp_path)


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("pilot", "Pilot excluded"),
        ("wrong_seed", "run identity"),
        ("fraction", "Invalid full evaluation"),
        ("wrong_step", "phase or step"),
    ],
)
def test_reject_corrupt_evaluations(tmp_path, fault, reason):
    config = dict(rank=32, pilot=fault == "pilot", levels=2, window=8, train_ids=list(range(128)))
    rows = [
        dict(config=config),
        dict(phase="initial", step=0),
        dict(phase="final", accuracy=0.0, per_prompt=[0] * 300),
    ]
    for row in rows:
        row.update(seed=1, condition="never")
    if fault == "wrong_seed":
        rows[-1]["seed"] = 2
    if fault == "fraction":
        rows[-1].update(per_prompt=[0.1] * 300, accuracy=0.1)
    (tmp_path / "1-never.jsonl").write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match=reason):
        read_runs(tmp_path)
