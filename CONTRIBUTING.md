# Contributing

Thanks for helping. Bug reports, reproduction attempts and critiques of the method are all welcome.

## Set up

```bash
uv sync --locked --extra dev
uv run --extra dev pytest -q -m "not integration"
uv run --extra dev ruff check . && uv run --extra dev ruff format --check .
```

Integration tests need the pinned datasets. See [Reproduce the analysis](README.md#reproduce-the-analysis).

## Rules for changes

- **Keep the pairing.** Every method must see the same seeds, training order, test questions and probes. `scripts/compare_windows.py` checks this. Do not weaken its checks.
- **Do not edit saved logs.** Result folders are measurements. To change a result, rerun the experiment and add the new logs.
- **Training runs on remote GPU workers only.** `src/lophd/runtime.py` blocks local training on purpose.
- **Do not commit large files.** Checkpoints (`*.pt`) and dataset caches stay out of git.
- **Report claims with uncertainty.** Give the paired difference across seeds and its spread, not only the means.

## Pull requests

Open an issue first for large changes. Keep each pull request to one topic, and fill in the template.
