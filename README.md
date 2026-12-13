# LOPHD

**What if the teacher starts each level from the student?**

In [OPHD](https://arxiv.org/abs/2612.08251), a teacher model practices ahead with GRPO and a student learns from the teacher’s answers. The two never sync. **LOPHD** copies the student’s weights into the teacher after every level, so the teacher always restarts from where the student is. We compare both with OPD, the method OPHD is meant to replace: train the teacher fully first, then teach the student.

[Open the interactive results page](docs/index.html) (download it and open it in a browser).

## What we found

- **OPHD and OPD scored within 0.7 points of each other** on every dataset. OPHD trained 9–15% faster.
- **Taking the student’s optimizer memory hurt.** GSM8K fell 1.4 to 5.2 points at every window. SVAMP fell 1.3 and 3.8 points at windows 8 and 16. Every seed was lower.
- **Keeping the teacher’s own optimizer memory changed nothing we could detect.**
- **On ARC-Challenge, no change was detectable either way.** Five seeds can only detect changes of about 2.5 points there.

## How one level works

1. The teacher trains with GRPO for a window of 8, 16 or 40 updates.
2. The teacher pauses. The student learns from the teacher’s answers from that window.
3. The next level starts. OPHD leaves the teacher as it is. LOPHD copies the student’s weights into the teacher. The teacher either keeps its own optimizer memory (what AdamW remembers about recent updates) or takes the student’s.

## Student accuracy (%)

Average of five seeds on 300 test questions. OPD has no window. **Bold** means lower than OPHD on every seed.

| Dataset | OPD | Window | OPHD | LOPHD, teacher memory | LOPHD, student memory |
|---|---:|---:|---:|---:|---:|
| ARC-Challenge | 61.98 | 8 | 61.35 | 60.68 | 61.55 |
| | | 16 | 61.60 | 61.43 | 62.35 |
| | | 40 | 61.37 | 61.22 | 61.88 |
| GSM8K | 10.48 | 8 | 10.57 | 10.35 | **5.40** |
| | | 16 | 10.55 | 10.53 | **5.48** |
| | | 40 | 10.57 | 10.28 | **9.22** |
| SVAMP | 43.85 | 8 | 43.97 | 44.13 | **42.65** |
| | | 16 | 43.85 | 43.93 | **40.08** |
| | | 40 | 43.80 | 44.07 | 44.17 |

## Limits

This is a small study: Qwen3-0.6B-Base, short answers, 80 updates per model, five seeds, 180 runs. The paper used Qwen3-8B with long reasoning, where it reports its gains. We did not test that. The SVAMP window-8 runs used a different setup.

## Reproduce

```bash
uv sync --locked --extra dev
uv run python scripts/compare_windows.py .
uv run --extra dev pytest -q -m "not integration"
```

This rebuilds the results from the saved logs. For GPU training, see [docs/reproduce.md](docs/reproduce.md).

## Folders

- `window8_rank32`, `window16_rank32`, `window40_rank32`: OPHD and LOPHD logs
- `grpo_rank32`: GRPO teachers, also used for OPD
- `opd_rank32`: OPD logs
- `src`, `scripts`, `tests`: code

MIT license. See [CONTRIBUTING.md](CONTRIBUTING.md) to get involved.

## References

1. Sarthak Harne, Yash Pandya, Akshay Nambi. *Off-Policy Hindsight Distillation.* arXiv:2612.08251, 2026. https://arxiv.org/abs/2612.08251
2. Rishabh Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes.* ICLR 2024. https://arxiv.org/abs/2306.13649 (OPD)
3. Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300, 2024. https://arxiv.org/abs/2402.03300 (GRPO)
