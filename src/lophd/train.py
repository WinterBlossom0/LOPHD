"""Paired distillation runs, a standalone GRPO reference and on-policy distillation baselines."""

import argparse
import copy
import gc
import io
import json
import random
import re
import time
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path

import torch

from .objectives import compare, group_advantage, synchronize
from .recovery import adapters, restore_level, save_level
from .rollouts import load, prompts, sample, score
from .runtime import configure_gpu, require_worker
from .tasks import examples
from .updates import update

RANK = 32


@torch.no_grad()
def probe_logits(model, probe):
    return torch.cat(
        [
            score(model, batch, response).flatten(0, 1)[mask.flatten()]
            for batch, response, mask in probe
        ]
    )


def make_probe(tok, examples):
    probe = []
    for i in range(0, len(examples), 8):
        chunk = examples[i : i + 8]
        targets = tok(
            [" " + r["Answer"] + "\n" for r in chunk],
            padding=True,
            padding_side="right",
            add_special_tokens=False,
            return_tensors="pt",
        )
        probe.append(
            (prompts(tok, chunk), targets.input_ids.cuda(), targets.attention_mask.cuda().bool())
        )
    return probe


@torch.no_grad()
def evaluate(model, tok, data):
    with torch.random.fork_rng(devices=[0]):
        accuracy, formatted, completions = [], [], []
        torch.manual_seed(217)
        for i in range(0, len(data), 8):
            if "task" in data[0] or "prefix" in data[0]:
                torch.manual_seed(217 + i)
            chunk = data[i : i + 8]
            *_, rewards, answers = sample(model, tok, chunk, group=4)
            accuracy.extend(rewards.mean(1).tolist())
            completions.extend(answers[j : j + 4] for j in range(0, len(answers), 4))
            for j, a in enumerate(answers):
                row = chunk[j // 4]
                if "prefix" in row:
                    options = re.findall(r"^([A-Z])\. ", row["question_concat"], re.MULTILINE)
                    formatted.append(a.strip() in options)
                else:
                    formatted.append(bool(re.fullmatch(r"-?[0-9]+", a.strip())))
        return accuracy, sum(formatted) / len(formatted), completions


def make_policy(args, base):
    require_worker()
    from peft import LoraConfig, get_peft_model

    depth = base.config.num_hidden_layers
    if args.layers > depth:
        raise ValueError("Adapter layer count exceeds model depth")
    config = LoraConfig(
        r=RANK,
        lora_alpha=2 * RANK,
        target_modules=["q_proj", "v_proj"],
        layers_to_transform=list(range(depth - args.layers, depth)),
        lora_dropout=0.0,
    )
    return get_peft_model(copy.deepcopy(base).cuda(), config).eval()


def make_optimizer(args, model):
    params = [p for p in model.parameters() if p.requires_grad]
    if len(params) != 4 * args.layers or not all(RANK in p.shape for p in params):
        raise ValueError("Unexpected trainable adapter shapes")
    return torch.optim.AdamW(params, lr=args.lr, fused=True)


def make_pair(args, base):
    teacher = make_policy(args, base)
    shared = {id(p): p for p in teacher.parameters() if not p.requires_grad}
    student = copy.deepcopy(teacher, memo=shared)
    return teacher, student, make_optimizer(args, teacher), make_optimizer(args, student)


def grpo_step(policy, optimizer, tok, chunk, microbatch):
    tic = time.monotonic()
    batch, response, valid, generated, rewards, _ = sample(policy, tok, chunk)
    outcome = group_advantage(rewards).reshape(-1, 1)
    item = (batch, response, generated, valid, outcome)
    sampled = time.monotonic()
    norm = update(policy, optimizer, *item, microbatch_size=microbatch)
    updated = time.monotonic()
    metrics = dict(
        generation_s=sampled - tic,
        update_s=updated - sampled,
        reward=rewards.mean().item(),
        norm=norm,
        mixed=(outcome != 0).float().mean().item(),
    )
    return item, metrics


OBJECTIVES = {"opd": "KL", "opd-d": "D"}


def opd_step(student, optimizer, teacher, tok, chunk, microbatch, objective):
    """The student answers, then the finished GRPO teacher scores every token."""
    tic = time.monotonic()
    batch, response, valid, generated, rewards, _ = sample(student, tok, chunk)
    sampled = time.monotonic()
    norm = update(
        student,
        optimizer,
        batch,
        response,
        generated,
        valid,
        None,
        teacher,
        microbatch_size=microbatch,
        objective=objective,
    )
    updated = time.monotonic()
    metrics = dict(
        generation_s=sampled - tic,
        update_s=updated - sampled,
        reward=rewards.mean().item(),
        norm=norm,
    )
    return metrics


@torch.no_grad()
def load_teacher(folder, seed, teacher, probe, config):
    """Load the finished standalone GRPO adapter for this seed and check it."""
    rows = [json.loads(line) for line in (folder / f"{seed}-grpo.jsonl").read_text().splitlines()]
    saved, final = rows[0]["config"], rows[-1]
    if rows[0].get("condition") != "grpo" or saved.get("objective") != "GRPO":
        raise ValueError("Teacher log is not a standalone GRPO run")
    for key in ("task", "lr", "layers", "rank", "steps", "train_ids"):
        if saved[key] != config[key]:
            raise ValueError(f"GRPO teacher differs in {key}")
    blob = (folder / f"{seed}-grpo.pt").read_bytes()
    digest = sha256(blob).hexdigest()
    if (
        final["phase"] != "final"
        or not final["adapter_verified"]
        or final["adapter_sha256"] != digest
    ):
        raise ValueError("GRPO teacher checkpoint does not match its log")
    state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    params = {k: p for k, p in teacher.named_parameters() if p.requires_grad}
    if state.keys() != params.keys():
        raise ValueError("GRPO teacher adapter mismatch")
    for name, p in params.items():
        p.copy_(state[name])
    t_probe = probe_logits(teacher, probe)
    last = [r for r in rows if r.get("phase") == "grpo"][-1]
    if last["step"] != config["steps"] or abs(entropy(t_probe) - last["entropy"]) > 1e-4:
        raise ValueError("GRPO teacher probe entropy does not match its log")
    return t_probe, digest


def entropy(logits):
    logp = logits.float().log_softmax(-1)
    return -(logp.exp() * logp).sum(-1).mean().item()


def memory():
    return dict(
        peak_allocated=torch.cuda.max_memory_allocated(),
        peak_reserved=torch.cuda.max_memory_reserved(),
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
    )


def verify_adapter(path, teacher, probe, expected):
    """Replace the teacher adapters with the serialized student and check logits."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    params = {k: p for k, p in teacher.named_parameters() if p.requires_grad}
    if state.keys() != params.keys():
        raise ValueError("Adapter key mismatch")
    with torch.no_grad():
        for name, p in params.items():
            if not torch.isfinite(state[name]).all():
                raise ValueError("Nonfinite adapter weights")
            p.copy_(state[name])
    torch.testing.assert_close(probe_logits(teacher, probe), expected, rtol=0, atol=0)


def check_pair(reference, record):
    """Compare unrounded first-level measurements before any weight transfer."""
    if reference is None:
        return
    expected = reference[(record["phase"], record["step"])]
    for field in ("reward", "mixed", "teacher_entropy", "student_entropy", "norm"):
        if field in expected and abs(expected[field] - record[field]) >= 1e-5:
            raise ValueError(
                f"Unmatched first level at {record['phase']} {record['step']}, {field}"
            )


def run(args, tok, base, train, probe, test, seed, condition):
    require_worker()
    path = args.output / f"{seed}-{condition}.jsonl"
    reference = None
    standalone = condition == "grpo"
    distill = condition in OBJECTIVES
    if condition in ("keep", "copy"):
        baseline = args.output / f"{seed}-never.jsonl"
        with baseline.open() as f:
            next(f)
            reference = {
                (r["phase"], r["step"]): r
                for r in (json.loads(next(f)) for _ in range(1 + 2 * args.window))
            }
    start = time.monotonic()
    rng = random.Random(seed)
    order = train.copy()
    rng.shuffle(order)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    if standalone:
        teacher = make_policy(args, base)
        opt_t = make_optimizer(args, teacher)
        pair = (teacher, opt_t)
    elif distill:
        # Same student initialization as the paired runs; the teacher optimizer is unused.
        teacher, student, _, opt_s = make_pair(args, base)
        pair = (student, opt_s)
    else:
        teacher, student, opt_t, opt_s = make_pair(args, base)
        pair = teacher, student, opt_t, opt_s
    config = vars(args) | {
        "output": str(args.output),
        "model": str(args.model),
        # Folder name only: a spot restart unpacks the teachers into a new temporary folder,
        # and teacher_sha256 already pins the exact teacher.
        "opd": Path(args.opd).name if getattr(args, "opd", None) else None,
        "microbatch_prompts": args.microbatch,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "rank": RANK,
        "alpha": 2 * RANK,
        "targets": ["q_proj", "v_proj"],
        "objective": "GRPO"
        if standalone
        else OBJECTIVES.get(condition, getattr(args, "objective", "D")),
        "train_ids": [r["ID"] for r in order[: args.steps * 8]],
    }
    if distill:
        t_probe, config["teacher_sha256"] = load_teacher(args.opd, seed, teacher, probe, config)
    recovery = args.output / f"{seed}-{condition}.resume"
    completed, history = 0, ""
    if args.recover and path.exists():
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if (
            any((r["seed"], r["condition"]) != (seed, condition) for r in rows)
            or rows[0]["config"] != config
            or rows[-1]["phase"] != "final"
            or not rows[-1]["adapter_verified"]
            or not path.with_suffix(".pt").exists()
            or rows[-1].get("adapter_sha256")
            != sha256(path.with_suffix(".pt").read_bytes()).hexdigest()
        ):
            raise ValueError("Invalid completed run")
        print("SKIP", path, flush=True)
        return
    if args.recover and recovery.exists():
        completed, history, elapsed = restore_level(recovery, pair, seed, condition, config)
        start -= elapsed
        print("RESUME", path, completed, flush=True)
    print("START", time.time(), args.task, seed, condition, flush=True)
    partial = path.with_suffix(".jsonl.partial")
    with partial.open("w" if args.recover else "x") as f:

        def log(**record):
            if (
                reference is not None
                and record.get("phase") in {"initial", "teacher", "replay"}
                and record["step"] <= args.window
            ):
                check_pair(reference, record)
            print(
                json.dumps(
                    dict(
                        seed=seed, condition=condition, seconds=time.monotonic() - start, **record
                    ),
                    allow_nan=False,
                ),
                file=f,
                flush=True,
            )

        evaluated = teacher if standalone else student
        s_probe = probe_logits(evaluated, probe)
        if history:
            f.write(history)
            f.flush()
        else:
            log(config=config)
            if standalone:
                initial = dict(entropy=entropy(s_probe))
            else:
                initial = compare(t_probe if distill else s_probe, s_probe)
            log(step=0, phase="initial", **initial)
        if distill:
            for step in range(completed + 1, args.steps + 1):
                metrics = opd_step(
                    student,
                    opt_s,
                    teacher,
                    tok,
                    order[(step - 1) * 8 : step * 8],
                    args.microbatch,
                    OBJECTIVES[condition],
                )
                s_probe = probe_logits(student, probe)
                log(step=step, phase="student", **metrics, **compare(t_probe, s_probe))
                if step % 8 == 0 or step == args.steps:
                    if args.recover:
                        save_level(recovery, pair, step, partial)
                    print(path, step, round(time.monotonic() - start, 1), "s", memory(), flush=True)
        elif standalone:
            for step in range(completed + 1, args.steps + 1):
                _, metrics = grpo_step(
                    teacher, opt_t, tok, order[(step - 1) * 8 : step * 8], args.microbatch
                )
                s_probe = probe_logits(teacher, probe)
                log(step=step, phase="grpo", entropy=entropy(s_probe), **metrics)
                if step % 8 == 0 or step == args.steps:
                    if args.recover:
                        save_level(recovery, pair, step, partial)
                    print(path, step, round(time.monotonic() - start, 1), "s", memory(), flush=True)
        else:
            for level in range(completed, args.levels):
                buffer = []
                for b in range(args.window):
                    step = level * args.window + b + 1
                    item, metrics = grpo_step(
                        teacher, opt_t, tok, order[(step - 1) * 8 : step * 8], args.microbatch
                    )
                    buffer.append(item)
                    t_probe = probe_logits(teacher, probe)
                    log(step=step, phase="teacher", **metrics, **compare(t_probe, s_probe))
                for b, item in enumerate(buffer):
                    tic = time.monotonic()
                    norm = update(
                        student,
                        opt_s,
                        *item,
                        teacher=teacher,
                        microbatch_size=args.microbatch,
                        objective=getattr(args, "objective", "D"),
                    )
                    updated = time.monotonic()
                    s_probe = probe_logits(student, probe)
                    log(
                        step=level * args.window + b + 1,
                        phase="replay",
                        update_s=updated - tic,
                        norm=norm,
                        **compare(t_probe, s_probe),
                    )
                synchronize(teacher, student, opt_t, opt_s, condition)
                t_probe = probe_logits(teacher, probe)
                if condition != "never":
                    torch.testing.assert_close(t_probe, s_probe)
                log(step=step, phase="boundary", **memory(), **compare(t_probe, s_probe))
                if args.recover:
                    save_level(recovery, pair, level + 1, partial)
                print(
                    path,
                    step,
                    round(time.monotonic() - start, 1),
                    "s",
                    round(torch.cuda.max_memory_allocated() / 1e9, 2),
                    "GB",
                    flush=True,
                )
        if not args.pilot:
            checkpoint = path.with_suffix(".pt")
            pending = path.with_suffix(".pt.partial")
            torch.save(adapters(evaluated), pending)
            verify_adapter(pending, teacher, probe, s_probe)
            pending.rename(checkpoint)
        results, format_rate, completions = evaluate(evaluated, tok, test)
        log(
            phase="final",
            **memory(),
            adapter_verified=not args.pilot,
            adapter_sha256=None if args.pilot else sha256(checkpoint.read_bytes()).hexdigest(),
            format_rate=format_rate,
            accuracy=sum(results) / len(results),
            per_prompt=results,
            scored_answers=completions,
        )

    partial.rename(path)
    if args.recover:
        recovery.unlink(missing_ok=True)
    print("FINISH", time.time(), path, memory(), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--grpo", action="store_true", help="Run only 80 reward-based policy updates"
    )
    parser.add_argument(
        "--opd",
        type=Path,
        help="Folder of finished GRPO teachers; run classic and OPHD-score on-policy distillation",
    )
    parser.add_argument("--window", type=int, choices=(8, 16, 40))
    parser.add_argument("--levels", type=int, choices=range(2, 13))
    parser.add_argument("--layers", type=int, default=4, choices=range(1, 29))
    parser.add_argument(
        "--model", type=Path, required=True, help="Local Qwen3-0.6B-Base directory on the worker"
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--task", choices=["svamp", "gsm8k", "arc"], default="svamp")
    parser.add_argument("--recover", action="store_true")
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8), default=1)
    parser.add_argument(
        "--vd", action="store_true", help="Student replay uses OPHD (V+D): outcome plus score"
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=("never", "keep", "copy"),
        default=["never", "keep", "copy"],
        help="Window arms to run, in order",
    )
    args = parser.parse_args(argv)
    require_worker()
    if args.grpo and args.opd:
        parser.error("Choose either --grpo or --opd")
    if args.vd and (args.grpo or args.opd):
        parser.error("--vd only applies to window runs")
    if len(set(args.arms)) != len(args.arms) or args.arms[0] != "never":
        parser.error("List each arm once, starting with never (the pairing reference)")
    args.objective = "VD" if args.vd else "D"
    if args.grpo or args.opd:
        if args.window is not None or args.levels is not None:
            parser.error("Standalone GRPO and on-policy distillation have no replay schedule")
        args.steps = 80
    else:
        args.window = args.window or 8
        args.levels = args.levels or 10
        args.steps = args.window * args.levels
    if args.pilot and args.recover:
        parser.error("Recovery requires a full run")
    if len(set(args.seeds)) != len(args.seeds) or not 0 < args.lr < 1:
        parser.error("Use distinct seeds and a learning rate between zero and one.")
    configure_gpu()
    args.output.mkdir(parents=True, exist_ok=args.recover)
    tok, base = load(args.model)
    train = examples(args.task, "train")
    random.Random(217).shuffle(train)
    probe_ids = [r["ID"] for r in train[:16]]
    probe = make_probe(tok, train[:16])
    test = train[16:48] if args.pilot else examples(args.task, "test")
    train = train[48:]
    if len(train) < args.steps * 8:
        raise ValueError("Too few training questions for the requested levels")
    for key in ("ID", "question_concat"):
        if {r[key] for r in train} & {r[key] for r in test}:
            raise ValueError(f"Train/test overlap on {key}")
    manifest = {
        "dependencies": {
            pkg: version(pkg)
            for pkg in (
                "torch",
                "peft",
                "transformers",
                "pyarrow",
                "accelerate",
                "huggingface-hub",
                "numpy",
            )
        },
        "gpu": torch.cuda.get_device_name(),
        "source_sha256": {
            p.name: sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")
        },
        "train_sha256": sha256(json.dumps(train, sort_keys=True).encode()).hexdigest(),
        "test_sha256": sha256(json.dumps(test, sort_keys=True).encode()).hexdigest(),
        "probe_ids": probe_ids,
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Recovery environment or dataset mismatch")
    else:
        pending_manifest = manifest_path.with_suffix(".tmp")
        pending_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True))
        pending_manifest.replace(manifest_path)
    if (args.output / "base.json").exists():
        saved = json.loads((args.output / "base.json").read_text())
        if (
            saved["ids"] != [r["ID"] for r in test]
            or len(saved["per_prompt"]) != len(test)
            or saved["accuracy"] != sum(saved["per_prompt"]) / len(test)
        ):
            raise ValueError("Invalid baseline during recovery")
    elif not args.pilot:
        baseline, base_rate, completions = evaluate(base.cuda(), tok, test)
        base.cpu()
        with (args.output / "base.tmp").open("w") as f:
            json.dump(
                dict(
                    format_rate=base_rate,
                    accuracy=sum(baseline) / len(baseline),
                    per_prompt=baseline,
                    scored_answers=completions,
                    ids=[r["ID"] for r in test],
                ),
                f,
            )
        (args.output / "base.tmp").replace(args.output / "base.json")
    for seed in args.seeds:
        if args.grpo:
            conditions = ("grpo",)
        elif args.opd:
            conditions = tuple(OBJECTIVES)
        else:
            conditions = tuple(args.arms)
        for condition in conditions:
            run(args, tok, base, train, probe, test, seed, condition)
            gc.collect()
            print("RELEASED", torch.cuda.memory_allocated(), flush=True)


if __name__ == "__main__":
    main()
