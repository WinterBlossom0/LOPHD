"""Generation and scoring for short-answer tasks."""

import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .runtime import require_worker

EXAMPLES = """Question: Kim has 23 pens. She gives 8 to Ben. How many does she have left?
Answer: 15
Question: Lee bought 4 bags with 3 apples each. How many apples did he buy?
Answer: 12
"""


def load(model_path: Path):
    require_worker()
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.float32
    ).eval()
    model.requires_grad_(False)
    return tok, model


def prompts(tok, examples):
    texts = [
        row.get("prefix", EXAMPLES) + "Question: " + row["question_concat"] + "\nAnswer:"
        for row in examples
    ]
    return tok(texts, padding=True, return_tensors="pt").to("cuda")


@torch.no_grad()
def sample(model, tok, examples, group=8, length=8, *, stress=False):
    if examples[0].get("task") == "gsm8k":
        length = 12
    batch = prompts(tok, examples)
    ids, mask = batch.input_ids, batch.attention_mask
    out = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    cache.batch_repeat_interleave(group)
    logits = out.logits[:, -1].repeat_interleave(group, 0)
    mask = mask.repeat_interleave(group, 0)
    alive = torch.ones(len(mask), dtype=torch.bool, device=ids.device)
    stops = torch.tensor(
        [tok.eos_token_id, *tok.encode("\n", add_special_tokens=False)], device=ids.device
    )
    tokens, valid, generated = [], [], []
    for i in range(length):
        logp = logits.float().log_softmax(-1)
        token = torch.multinomial(logp.exp(), 1)
        tokens.append(token)
        valid.append(alive)
        generated.append(logp.gather(1, token))
        if not stress:
            alive = alive & ~torch.isin(token[:, 0], stops)
        if i + 1 == length or not alive.any():
            break
        mask = torch.cat((mask, torch.ones_like(token)), dim=1)
        out = model(
            input_ids=token,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        logits = out.logits[:, -1]
        cache = out.past_key_values
    response = torch.cat(tokens, 1)
    valid = torch.stack(valid, 1)
    answers = tok.batch_decode(
        response.masked_fill(~valid, tok.pad_token_id), skip_special_tokens=True
    )
    if examples[0].get("task") == "gsm8k":
        answers = [
            a.replace(",", "") if re.fullmatch(r"[ \t]*-?\d{1,3}(,\d{3})+[ \t]*\n?", a) else a
            for a in answers
        ]
    correct = [
        bool(re.fullmatch(r"[ \t]*" + re.escape(examples[j // group]["Answer"]) + r"[ \t]*\n?", a))
        for j, a in enumerate(answers)
    ]
    rewards = torch.tensor(correct, device=ids.device).view(-1, group).float()
    return batch, response, valid, torch.cat(generated, 1), rewards, answers


def score(model, batch, response):
    """Return full logits at response positions under the sampled prefixes."""
    group = len(response) // len(batch.input_ids)
    ids = batch.input_ids.repeat_interleave(group, 0)
    mask = batch.attention_mask.repeat_interleave(group, 0)
    inputs = torch.cat((ids, response[:, :-1]), 1)
    attention = torch.cat((mask, torch.ones_like(response[:, :-1])), 1)
    return model(
        input_ids=inputs,
        attention_mask=attention,
        use_cache=False,
        logits_to_keep=response.shape[1],
    ).logits


def log_probs(model, batch, response):
    logits = score(model, batch, response)
    return logits.float().log_softmax(-1).gather(-1, response.unsqueeze(-1)).squeeze(-1)
