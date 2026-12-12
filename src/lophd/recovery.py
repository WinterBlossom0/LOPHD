"""Save complete level boundaries. Replay buffers are empty at these points."""

import json

import torch


def adapters(model):
    return {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}


def save_level(path, pair, level, log):
    n = len(pair) // 2
    state = dict(
        level=level,
        history=log.read_text(),
        models=[adapters(model) for model in pair[:n]],
        optimizers=[opt.state_dict() for opt in pair[n:]],
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state() if next(pair[0].parameters()).is_cuda else None,
    )
    pending = path.with_suffix(".tmp")
    torch.save(state, pending)
    pending.replace(path)


@torch.no_grad()
def restore_level(path, pair, seed, arm, config):
    state = torch.load(path, map_location="cpu", weights_only=True)
    rows = [json.loads(line) for line in state["history"].splitlines()]
    level = state["level"]
    n = len(pair) // 2
    if arm in ("grpo", "opd", "opd-d"):
        phase = "grpo" if arm == "grpo" else "student"
        limit, stride, step = config["steps"], 1, level
    else:
        limit, stride, phase, step = (
            config["levels"],
            2 * config["window"] + 1,
            "boundary",
            level * config["window"],
        )
    if (
        rows[0]["config"] != config
        or any(r["seed"] != seed or r["condition"] != arm for r in rows)
        or not 1 <= level <= limit
        or len(rows) != 2 + level * stride
        or rows[-1]["phase"] != phase
        or rows[-1]["step"] != step
    ):
        raise ValueError("Checkpoint does not match the requested run")
    for model, weights in zip(pair[:n], state["models"], strict=True):
        params = {k: v for k, v in model.named_parameters() if v.requires_grad}
        if params.keys() != weights.keys():
            raise ValueError("Checkpoint adapter mismatch")
        for name, param in params.items():
            param.copy_(weights[name])
    for opt, saved in zip(pair[n:], state["optimizers"], strict=True):
        opt.load_state_dict(saved)
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"])
    return level, state["history"], rows[-1]["seconds"]
