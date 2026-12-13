# LOPHD

**What if the teacher starts each level from the student?**

In [OPHD](https://arxiv.org/abs/2612.08251), a teacher model practices ahead with GRPO and a student learns from the teacher’s answers. The two never sync. The paper presents OPHD as a drop-in replacement for GRPO. **LOPHD** copies the student’s weights into the teacher after every level, so the teacher always restarts from where the student is. We compare both with plain GRPO and with OPD: train the teacher fully first, then teach the student.

[Open the results page](docs/index.html) (download it and open it in a browser) for an animation of each method, every score by seed, and a one-image poster.

## What we found

- **Plain GRPO did as well as OPHD.** It scored at or above OPHD in every dataset and window, and trained in about half the time. OPHD’s teacher is this same GRPO run, so OPHD costs GRPO plus the student’s replay.
- **Adding GRPO’s reward to OPHD (V+D) also scored about the same as plain GRPO.** It was within noise of GRPO in every dataset and window. It was clearly higher than OPHD (D) and OPD only on SVAMP at window 40, by 0.6 to 0.7 points.
- **OPHD and OPD scored within 0.7 points of each other.** The only gap beyond noise was ARC at window 40, where OPD was 0.6 points higher. OPHD trained 8–15% faster than OPD, counting the training of OPD’s teacher.
- **Taking the student’s optimizer memory hurt.** GSM8K fell 1.4 to 5.2 points at every window. SVAMP fell 1.3 and 3.8 points at windows 8 and 16. Every seed was lower. On GSM8K, the teacher then barely learned.
- **Keeping the teacher’s own optimizer memory could not be told apart from OPHD**, with D or V+D.
- **On ARC-Challenge, neither LOPHD version changed accuracy detectably.** Five seeds can only detect changes of about 2.5 points there.

## How one level works

1. The teacher trains with GRPO for a window of 8, 16 or 40 updates.
2. The teacher pauses. The student learns from the teacher’s answers from that window.
3. The next level starts. OPHD leaves the teacher as it is. LOPHD copies the student’s weights into the teacher. The teacher either keeps its own optimizer memory (what AdamW remembers about recent updates) or takes the student’s.

## Student accuracy (%)

Average of five seeds on 300 test questions. GRPO and OPD have no window. **Bold** means lower than OPHD on every seed.

| Dataset | GRPO | OPD | Window | OPHD | LOPHD, teacher memory | LOPHD, student memory |
|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 62.08 | 61.98 | 8 | 61.35 | 60.68 | 61.55 |
| | | | 16 | 61.60 | 61.43 | 62.35 |
| | | | 40 | 61.37 | 61.22 | 61.88 |
| GSM8K | 10.73 | 10.48 | 8 | 10.57 | 10.35 | **5.40** |
| | | | 16 | 10.55 | 10.53 | **5.48** |
| | | | 40 | 10.57 | 10.28 | **9.22** |
| SVAMP | 44.15 | 43.85 | 8 | 43.97 | 44.13 | **42.65** |
| | | | 16 | 43.85 | 43.93 | **40.08** |
| | | | 40 | 43.80 | 44.07 | 44.17 |

## OPHD with GRPO’s reward (V+D, %)

In OPHD (V+D), each token’s score starts from GRPO’s reward for the whole answer, and the teacher’s score can at most double or remove it. We ran it at windows 8 and 40. Its teacher matched the GRPO run exactly at every step.

| Dataset | Window | OPHD (V+D) | LOPHD, teacher memory (V+D) | OPHD (D) | GRPO | OPD |
|---|---:|---:|---:|---:|---:|---:|
| ARC-Challenge | 8 | 61.28 | 61.65 | 61.35 | 62.08 | 61.98 |
| | 40 | 60.93 | 62.08 | 61.37 | 62.08 | 61.98 |
| GSM8K | 8 | 10.72 | 10.30 | 10.57 | 10.73 | 10.48 |
| | 40 | 10.28 | 10.52 | 10.57 | 10.73 | 10.48 |
| SVAMP | 8 | 43.97 | 44.50 | 43.97 | 44.15 | 43.85 |
| | 40 | **44.48** | 44.43 | 43.80 | 44.15 | 43.85 |

**Bold**: higher than OPHD (D) and OPD on every seed. Paired differences with 95% intervals are in [vd_comparison.csv](vd_comparison.csv).

## Limits

This is a small study: Qwen3-0.6B-Base, short answers, 80 updates per model, five seeds, 240 runs.

- The paper used Qwen3-8B in thinking mode on instruction following, search and tool calling. We did not test those.
- We ran OPHD (V+D), the paper’s best version, only at windows 8 and 40.
- Our answers are a few tokens long, so there is little for token-by-token teaching or resets to change.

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
- `vd_window8_rank32`, `vd_window40_rank32`: OPHD (V+D) logs
- `src`, `scripts`, `tests`: code

MIT license. See [CONTRIBUTING.md](CONTRIBUTING.md) to get involved.

## References

1. Sarthak Harne, Yash Pandya, Akshay Nambi. *Off-Policy Hindsight Distillation.* arXiv:2612.08251, 2026. https://arxiv.org/abs/2612.08251
2. Rishabh Agarwal et al. *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes.* ICLR 2024. https://arxiv.org/abs/2306.13649 (OPD)
3. Zhihong Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300, 2024. https://arxiv.org/abs/2402.03300 (GRPO)
