"""Single-domain OPHD and LOPHD. Log probabilities use natural logarithms."""

import torch


def group_advantage(rewards):
    """Eq. 1, with one row per prompt and one column per rollout."""
    rewards = rewards.float()
    std = rewards.std(dim=-1, correction=0, keepdim=True)
    return (rewards - rewards.mean(-1, keepdim=True)) / std.masked_fill(std == 0, 1)


def hindsight(current, frozen, outcome=None, clip=0.005):
    """Eqs. 2–5. Pass outcome with a trailing singleton token dimension."""
    with torch.no_grad():
        score = (frozen - current).clamp(-clip, clip) / clip
        return score if outcome is None else outcome + outcome.abs() * score


def reverse_kl(current, frozen):
    """Classic on-policy distillation: teacher minus student log-probability per token."""
    with torch.no_grad():
        return frozen - current


def policy_loss(current, generated, advantage, mask):
    """Negative token-mean clipped surrogate, using the generating teacher."""
    ratio = (current - generated.detach()).exp()
    advantage = advantage.detach()
    value = torch.minimum(ratio * advantage, ratio.clamp(0.8, 1.28) * advantage)
    return -value[mask].mean()


@torch.no_grad()
def compare(teacher_logits, student_logits):
    """Mean entropy and forward KL in nats on the same probe positions."""
    t, s = [x.float().log_softmax(-1) for x in (teacher_logits, student_logits)]
    return dict(
        teacher_entropy=-(t.exp() * t).sum(-1).mean().item(),
        student_entropy=-(s.exp() * s).sum(-1).mean().item(),
        kl_teacher_student=(t.exp() * (t - s)).sum(-1).mean().item(),
    )


@torch.no_grad()
def synchronize(teacher, student, opt_t, opt_s, condition):
    """Only adapters differ. Never alias student AdamW moments in the teacher."""
    import copy

    if condition == "never":
        return
    if condition not in ("keep", "copy"):
        raise ValueError(condition)
    source = dict(student.named_parameters())
    for name, param in teacher.named_parameters():
        if param.requires_grad:
            param.copy_(source[name])
    if condition == "copy":
        opt_t.load_state_dict(copy.deepcopy(opt_s.state_dict()))
