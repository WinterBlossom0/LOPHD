"""Accumulate teacher or student gradients over groups of prompts."""

import torch
from transformers import BatchEncoding

from .objectives import hindsight, policy_loss, reverse_kl
from .rollouts import log_probs


def update(
    model,
    optimizer,
    batch,
    response,
    generated,
    valid,
    outcome,
    teacher=None,
    microbatch_size=1,
    objective="D",
):
    """Take one optimizer step. Each microbatch keeps all rollouts of its prompts.

    With a teacher, objective "D" uses the clipped OPHD score, "VD" adds the GRPO
    outcome to it as in OPHD (V+D), and "KL" uses the unclipped teacher minus student
    log-probability of classic on-policy distillation.
    """
    if objective not in ("D", "VD", "KL"):
        raise ValueError(objective)
    prompts = len(batch.input_ids)
    if microbatch_size < 1:
        raise ValueError("microbatch_size must be positive")
    if not prompts or not len(response) or len(response) % prompts:
        raise ValueError("Each prompt must have the same positive number of rollouts")
    group = len(response) // prompts
    counts = valid.reshape(prompts, -1).sum(dim=1).tolist()
    total = sum(counts)
    if not total:
        raise ValueError("A training batch needs at least one valid token")

    optimizer.zero_grad(set_to_none=True)
    for start in range(0, prompts, microbatch_size):
        end = min(start + microbatch_size, prompts)
        count = sum(counts[start:end])
        if not count:
            continue
        chunk = BatchEncoding(
            {
                "input_ids": batch.input_ids[start:end],
                "attention_mask": batch.attention_mask[start:end],
            }
        )
        rows = slice(start * group, end * group)
        if teacher is not None:
            with torch.no_grad():
                frozen = log_probs(teacher, chunk, response[rows])
        current = log_probs(model, chunk, response[rows])
        if teacher is None:
            advantage = outcome[rows]
        elif objective == "D":
            advantage = hindsight(current, frozen)
        elif objective == "VD":
            advantage = hindsight(current, frozen, outcome[rows])
        else:
            advantage = reverse_kl(current, frozen)
        loss = policy_loss(current, generated[rows], advantage, valid[rows])
        # The full loss averages tokens, so longer responses contribute more.
        (loss * (count / total)).backward()

    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return norm.item()
