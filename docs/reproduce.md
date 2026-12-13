# Reproducing LOPHD

## Analysis from the saved logs

From the repository root with Python 3.11+ and uv:

```bash
uv sync --locked --extra dev
uv run python scripts/compare_windows.py .
uv run --extra dev pytest -q -m "not integration"
```

The script checks that runs are paired, then rewrites `window_comparison.csv`, `baseline_comparison.csv`, `vd_comparison.csv` and the data embedded in `docs/index.html`. Open `docs/index.html?poster` in a browser for the one-image layout.

## Data and integration tests

Use a clean cache:

```bash
export HF_DATASETS_CACHE="$PWD/.data"
uv run python scripts/prepare_data.py
uv run --extra dev pytest -q -m integration
uv run python scripts/bundle.py --svamp --output /tmp/lophd.tgz
```

## Training on Lightning GPU jobs

Training runs as Lightning GPU jobs. The one exception is SVAMP at window 8, which ran on a different machine (see below).

1. Stage the source and the public dataset bundle on the worker.
2. From the unpacked bundle, set `LOPHD_BUNDLE` to the archive’s absolute path and `LOPHD_SHA256` to its SHA-256 digest.
3. Run `bash scripts/validate.sh` to validate.
4. For a full sweep, run one job per window with `LOPHD_FULL=1` and `LOPHD_SVAMP=1`. Set `LOPHD_WINDOW` and `LOPHD_LEVELS` to 8 and 10, 16 and 5, or 40 and 2. Set `LOPHD_SPOT=1` to save level checkpoints.

### On-policy distillation (OPD) baseline

OPD trains the student from the finished GRPO teacher of the same dataset and seed. Ship the teachers in the bundle, then run one job with `LOPHD_OPD=1`:

```bash
uv run python scripts/bundle.py --svamp --teachers grpo_rank32 --output /tmp/lophd-opd.tgz
```

Set `LOPHD_FULL=1`, `LOPHD_SVAMP=1`, `LOPHD_OPD=1` and `LOPHD_SPOT=1`. Each seed runs classic OPD (`opd`, unclipped teacher-minus-student log-probability) and OPD with the OPHD score (`opd-d`, clipped at C = 0.005). Before training, each run checks the teacher’s hash, question order and probe entropy against its GRPO log. Add `LOPHD_PILOT=1` for a short smoke test on seed 1.

### OPHD (V+D)

Set `LOPHD_VD=1` on a window job. The student replay then scores each token with the GRPO outcome plus the clipped OPHD score, as in the paper’s OPHD (V+D). Only OPHD (`never`) and LOPHD teacher memory (`keep`) run. Results go to a `vd-w<window>-progress` folder.

### Resuming a stopped spot job

With `LOPHD_SPOT=1`, progress is written to `<progress>-progress` in the job folder as training goes: finished runs and a checkpoint at every level. That folder survives a spot shutdown. To continue, launch the same job again with the same bundle and settings, plus `LOPHD_RESTORE=/teamspace/jobs/<old-job>/<progress>-progress`. Finished runs are skipped, and an unfinished run continues from its last saved level. `LOPHD_TASKS` limits a job to some datasets. `LOPHD_SEEDS` limits it to some seeds, for pilots only: each run records its seed list, and the analysis rejects a folder whose runs came from jobs with different seed lists.

The local lock uses PyTorch 2.13 for analysis. Lightning used PyTorch 2.14.0+cu130 on an RTX PRO 6000 Blackwell. The launcher pins the model revision and the worker packages. Run manifests record the environment and source hashes where available. To resume a job, use the source bundle that created its checkpoint.

## Measurement details

- **Runs.** 3 methods × 3 datasets × 3 windows × seeds 1–5 = 135 runs, plus 15 GRPO, 30 OPD and 60 OPHD (V+D) runs: 240 in all. Each dataset trains separately. Seeds change which 640 training questions are drawn, their order and sampling. Within a seed, every method sees the same questions in the same order. All seeds use the same 300 test questions.
- **Model.** Qwen3-0.6B-Base with rank-32 LoRA (alpha 64) on the query and value projections of the last four layers. Each model gets 80 updates of eight questions with eight sampled answers each.
- **Scoring.** Four sampled answers per test question at temperature 1.0, scored by exact match. ARC answers are letters. GSM8K and SVAMP answers are numbers. Generation stops at 8 tokens for ARC and SVAMP and at 12 for GSM8K. The original logs keep only per-question scores, so the answers cannot be rescored. The current code also saves the scored answers.
- **Entropy and KL.** Measured on 16 fixed training questions that are never used for updates, over the full vocabulary, along reference answer prefixes. Final comparisons use the last replay step of each level.
- **SVAMP at window 8.** These runs used different hardware, microbatching and software, so compare them across windows with extra care.
