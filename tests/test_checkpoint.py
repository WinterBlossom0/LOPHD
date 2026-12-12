"""CPU-only integrity checks on synthetic weights."""

import pytest
import torch

from lophd import train


def test_reload(tmp_path, monkeypatch):
    model = torch.nn.Linear(2, 2)
    model.bias.requires_grad_(False)
    original = model.weight.detach().clone()
    path = tmp_path / "adapter.pt"
    torch.save({"weight": original}, path)
    monkeypatch.setattr(train, "probe_logits", lambda m, x: m(x))
    inputs = torch.eye(2)
    expected = model(inputs).detach()
    with torch.no_grad():
        model.weight.zero_()
    train.verify_adapter(path, model, inputs, expected)
    torch.testing.assert_close(model.weight, original)
    torch.save({"weight": original * float("nan")}, path)
    with pytest.raises(ValueError, match="Nonfinite"):
        train.verify_adapter(path, model, inputs, expected)


@pytest.mark.parametrize("window", [16, 40])
def test_level_recovery(tmp_path, window):
    import json

    from lophd.recovery import restore_level, save_level

    def pair():
        t, s = torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)
        return t, s, torch.optim.AdamW(t.parameters()), torch.optim.AdamW(s.parameters())

    def advance(models):
        for model, opt in zip(models[:2], models[2:], strict=True):
            opt.zero_grad()
            model(torch.rand(3, 2)).sum().backward()
            opt.step()

    config = dict(window=window, levels=80 // window)
    log = tmp_path / "history"
    rows = [dict(config=config), dict(phase="initial")]
    rows.extend(
        dict(phase=phase, step=i + 1) for phase in ("teacher", "replay") for i in range(window)
    )
    rows.append(dict(phase="boundary", step=window, seconds=13.0))
    log.write_text(
        "".join(json.dumps(dict(seed=2, condition="keep", **row)) + "\n" for row in rows)
    )
    path = tmp_path / "level.resume"
    original = pair()
    advance(original)
    save_level(path, original, 1, log)
    advance(original)
    restored = pair()
    with pytest.raises(ValueError):
        restore_level(path, restored, 2, "copy", config)
    assert restore_level(path, restored, 2, "keep", config) == (1, log.read_text(), 13.0)
    advance(restored)
    for before, after in zip(original[:2], restored[:2], strict=True):
        for x, y in zip(before.parameters(), after.parameters(), strict=True):
            torch.testing.assert_close(x, y, atol=0, rtol=0)
