# LOPHD

**Level-based Off-Policy Hindsight Distillation**

**What happens if the teacher starts each level from the student’s weights?**

We varied how often the teacher resets and which optimizer state it keeps in an adaptation of [OPHD](https://arxiv.org/abs/2612.08251). Across the three windows, mean accuracy with student memory was **0.20–0.75 percentage points above OPHD on ARC-Challenge** and **1.35–5.17 points below OPHD on GSM8K**. With teacher memory, the difference ranged from −0.67 to +0.27 points across all three datasets.

[Interactive results](docs/index.html) · [Results image](docs/LOPHD.png) · [Results CSV](window_comparison.csv)

Download the HTML and open it in a browser to explore individual seeds and entropy curves offline.

## One level

[OPHD Algorithm 1](https://arxiv.org/pdf/2612.08251#page=5) has two phases. We use the paper’s distillation-only student objective, OPHD (D). LOPHD changes the boundary after student replay. Standalone GRPO trains a single policy and is separate from the 135 runs below.

1. The teacher trains on answer rewards for a window of 8, 16, or 40 updates. We save each batch of sampled answers.
2. The teacher freezes. The student replays the same batches and learns from the teacher’s token probabilities using the distillation-only objective.
3. The next level begins according to the method below. The student always keeps its own weights and optimizer.

| Method | Teacher weights | Teacher’s AdamW optimizer state |
|---|---|---|
| OPHD baseline | Keep | Keep |
| LOPHD · teacher memory | Copy student | Keep |
| LOPHD · student memory | Copy student | Copy student |

Optimizer memory tracks recent gradients and their scale. Copying it also copies the step counter. Only the LoRA adapters change.

## Student accuracy

Each number is a percentage averaged over five paired seeds. Bold marks the highest mean in each row. Small leads can change sign across seeds.

| Dataset | Window | OPHD | Teacher memory | Student memory |
|---|---:|---:|---:|---:|
| ARC-Challenge | 8 | 61.35 | 60.68 | **61.55** |
| | 16 | 61.60 | 61.43 | **62.35** |
| | 40 | 61.37 | 61.22 | **61.88** |
| GSM8K | 8 | **10.57** | 10.35 | 5.40 |
| | 16 | **10.55** | 10.53 | 5.48 |
| | 40 | **10.57** | 10.28 | 9.22 |
| SVAMP | 8 | 43.97 | **44.13** | 42.65 |
| | 16 | 43.85 | **43.93** | 40.08 |
| | 40 | 43.80 | 44.07 | **44.17** |

On GSM8K, student memory’s valid-answer rate rose from 67.1% at window 16 to 90.2% at window 40. Over the same windows, accuracy rose from 5.48% to 9.22% with student memory and from 10.55% to 10.57% with OPHD.

## What we measured

- **135 runs** across three methods, three datasets, three windows and seeds 1–5. Each dataset was trained separately. A seed fixes the order of 640 training records across methods and windows.
- **Qwen3-0.6B-Base** with rank-32 LoRA, alpha 64, on query and value projections of the final four layers. Each model gets 80 updates with eight questions and eight sampled answers per question. Windows 8, 16 and 40 give 10, 5 and 2 levels respectively.
- **Short-answer evaluation** on the same 300 held-out questions per dataset. We average exact matches across four sampled answers per question. ARC uses letters, the math tasks use numbers. Generation stops at 8 tokens for ARC and SVAMP or 12 for GSM8K. The original logs retain per-question scores, so individual responses cannot be rescored.
- **Entropy and KL divergence** use 16 fixed training probes excluded from updates. We measure distributions over the full vocabulary along reference answer prefixes. Final comparisons use the last replay step before synchronization.

This is an exploratory OPHD adaptation. Changing the window changes both replay timing and how often the teacher resets. Compare against OPHD at the same window. The 300 questions recur across seeds. The original SVAMP window-8 runs used different hardware, microbatching and software, so treat that cross-window comparison with extra caution.

## Reproduce the analysis

From the repository root with Python 3.11+ and uv, the saved logs are enough for the comparison.

```bash
uv sync --locked --extra dev
uv run python scripts/compare_windows.py .
uv run --extra dev pytest -q -m "not integration"
```

The script verifies pairing and regenerates the CSV and the data embedded in the HTML. Open `docs/index.html?poster` in a browser to view the single-image layout.

To prepare the pinned public datasets and run integration tests, use a clean cache.

```bash
export HF_DATASETS_CACHE="$PWD/.data"
uv run python scripts/prepare_data.py
uv run --extra dev pytest -q -m integration
uv run python scripts/bundle.py --svamp --output /tmp/lophd.tgz
```

Training is restricted to Lightning GPU jobs. Stage the source and public dataset bundle on the worker. From the unpacked bundle, set `LOPHD_BUNDLE` to the archive’s absolute path and `LOPHD_SHA256` to its SHA-256 digest. Run `bash scripts/validate.sh` for validation.

For a full sweep, use one job per window with `LOPHD_FULL=1` and `LOPHD_SVAMP=1`. Set `LOPHD_WINDOW` and `LOPHD_LEVELS` to 8 and 10, 16 and 5, or 40 and 2. Set `LOPHD_SPOT=1` to save level checkpoints.

The local lock uses PyTorch 2.13 for analysis. Lightning used PyTorch 2.14.0+cu130 on RTX PRO 6000 Blackwell. The launcher pins the model revision and worker packages. Run manifests record the measured environment and source hashes where available. The current code adds recovery checks and saves scored answers for future runs. For a resumed job, use the original source bundle that created its checkpoint.

The window-8 logs live in `full_rank32/{arc,gsm8k}` and `results_rank32` (SVAMP). The other logs live in `window16_rank32` and `window40_rank32`. Each dataset folder contains per-seed logs, accuracy and synchronization measurements.
