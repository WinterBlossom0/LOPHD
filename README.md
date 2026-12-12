# LOPHD

**Level-based Off-Policy Hindsight Distillation: what if the teacher starts each level from the student?**

[OPHD](https://arxiv.org/abs/2612.08251) trains a teacher ahead with GRPO, then a student learns from the teacher’s answers. The two never sync. **LOPHD** resets the teacher to the student’s weights after every level. The teacher either keeps its own optimizer memory or takes the student’s.

<p align="center"><img src="docs/LOPHD.png" width="460" alt="Results poster: student accuracy for OPHD and both LOPHD variants on ARC-Challenge, GSM8K and SVAMP"></p>

[Interactive results](docs/index.html) (download it and open it in a browser) · [Results CSV](window_comparison.csv)

## Findings

- **Student memory hurt.** GSM8K fell 1.4 to 5.2 points at every window. SVAMP fell 1.3 and 3.8 points at windows 8 and 16. Every seed was lower.
- **Teacher memory changed nothing we could detect** on any dataset.
- **ARC-Challenge showed no difference.** The 95% intervals run from about −1.7 to +3.0 points. Five seeds cannot detect changes under about 2.5 points there.

## How one level works

1. The teacher trains with GRPO for a window of 8, 16 or 40 updates. We save every batch of answers.
2. The teacher freezes. The student replays those batches and learns from the teacher’s token probabilities (OPHD’s distillation-only objective).
3. The next level starts. The student always keeps its own weights and optimizer.

| Method | Teacher weights | Teacher optimizer memory |
|---|---|---|
| OPHD baseline | Its own | Its own |
| LOPHD, teacher memory | Student’s | Its own |
| LOPHD, student memory | Student’s | Student’s (AdamW state and step counter) |

## Student accuracy (%)

Mean of five paired seeds on 300 test questions. OPHD is the student taught by the GRPO teacher. **Bold** means lower than OPHD on every seed (95% interval excludes zero).

| Dataset | Window | OPHD | Teacher memory | Student memory |
|---|---:|---:|---:|---:|
| ARC-Challenge | 8 | 61.35 | 60.68 | 61.55 |
| | 16 | 61.60 | 61.43 | 62.35 |
| | 40 | 61.37 | 61.22 | 61.88 |
| GSM8K | 8 | 10.57 | 10.35 | **5.40** |
| | 16 | 10.55 | 10.53 | **5.48** |
| | 40 | 10.57 | 10.28 | **9.22** |
| SVAMP | 8 | 43.97 | 44.13 | **42.65** |
| | 16 | 43.85 | 43.93 | **40.08** |
| | 40 | 43.80 | 44.07 | 44.17 |

## Scope

This is a small exploratory study: 135 runs of Qwen3-0.6B-Base with rank-32 LoRA, 80 updates per model and short answers. It differs from the paper in model (not Qwen3-8B with long reasoning), learning rate (1e-4, not 1e-5), questions per update (8, not 32) and sampling (temperature 1.0, not 0.6). We did not test long reasoning, where the paper reports its gains. Compare methods at the same window. The SVAMP window-8 runs used a different setup.

## Reproduce

```bash
uv sync --locked --extra dev
uv run python scripts/compare_windows.py .
uv run --extra dev pytest -q -m "not integration"
```

This rebuilds the CSV and the page data from the saved logs. For GPU training, data preparation and measurement details, see [docs/reproduce.md](docs/reproduce.md).

## Folders

- `window8_rank32`, `window16_rank32`, `window40_rank32`: per-seed logs for `arc`, `gsm8k` and `svamp`.
- `grpo_rank32`: a reference run that trains the teacher alone with GRPO.
- `baseline_comparison.csv`: the GRPO-only model compared with OPHD, seed by seed.
- `src`, `scripts`, `tests`: code, run scripts and tests.

MIT license. See [CONTRIBUTING.md](CONTRIBUTING.md) to get involved.
