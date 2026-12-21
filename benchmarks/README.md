# Reproduce the release measurements

Run these commands from the repository root. Build the optimized extension
before timing. Each fresh Python process imports it from `src/zukunft`.
The harness fixes thread counts before importing numerical libraries.

```sh
uv sync --python 3.13 --locked --extra gbm --extra torch --group reference
uv run --no-sync maturin develop --release --locked
uv run --no-sync python -m benchmarks.release --timeout 120 --output target/release-run.json
just benchmark-check target/release-run.json
```

Without an explicit output path the runner writes one JSON file per date and machine under
`benchmarks/results`. Give `--output` a new path when changing the build,
dependencies or data. Reusing the same output path resumes completed
measurements after an interruption. GitHub Actions uses the commit ID as
part of the file name. Use `--suite`, `--dataset`, `--model` or `--library`
to select a subset. Each option can be repeated.

### JSON format

The file is a UTF-8 array with one object per measurement. Its key is
the combination of machine, threads, suite, model, library, dataset,
series count, horizon, seasonal period and smoke flag. Repeating that
key replaces the measurement and preserves unrelated rows. The writer
uses an atomic rename after encoding the full file. Use a separate path
for each concurrent run.

The `versions` member is an object containing the installed package
versions. Missing metrics are JSON nulls. Durations use seconds, and
`peak_mb` records peak resident memory. `sample` is null for a full
panel. `timed_out` distinguishes a retry from a planned sample such as
the 128-series neural run. `timeout_seconds` and `sample_timeout_seconds`
record the requested and final time budgets when available.

Use the standard library to read the records directly. For example, from
the repository root, this selects warm AutoETS times for M4 monthly.

```python
import json
from pathlib import Path

directory = Path("benchmarks/results")
path = directory / (directory / "latest.txt").read_text().strip()
rows = json.loads(path.read_text(encoding="utf-8"))
times = {
    (row["library"], row["series"]): row["total"]
    for row in rows
    if row["suite"] == "statistical"
    and row["model"] == "AutoETS"
    and row["dataset"] == "m4.monthly"
}
```

### Recreate the environments

For the Apple M2 Pro runs use CPython 3.13.12 on macOS ARM64. The files
in `locks/` record the exact third-party packages of the three measured
environments, including hashes. Recreate each environment separately.
For example, after building the release extension in the checkout, run

```sh
uv venv --python 3.13.12 /tmp/zk-statistical
uv pip sync --python /tmp/zk-statistical/bin/python benchmarks/locks/pylock.statistical.toml
/tmp/zk-statistical/bin/python -m benchmarks.release --suite statistical
```

- `pylock.statistical.toml` covers StatsForecast and the competition
  panels outside the neural and M4 daily MLForecast comparisons.
- `pylock.frames.toml` covers the paired M4 daily feature, LightGBM and
  cross-validation runs.
- `pylock.neural.toml` covers the 128-series M4 neural comparisons.

The result file also records the versions reported by the process that
executed each cell. The development lock can select different versions
from those installed on the benchmark machine. Use Python 3.13 for the
full suite so the reference libraries and PyTorch have compatible wheels.

## Reading the numbers

Each replicate times a first fit and prediction, then repeats both operations
in the same process. The median of three fresh processes is recorded. An
individual full-panel attempt has a 120-second limit for startup, both runs
and scoring. A timeout restarts all three replicates on the first 32 series
in sorted key order. Subsequent timeouts reduce the sample to 8, 2 and 1.
If one series still exceeds the limit, the runner records the timeout and
restarts three single-series measurements with a final 900-second budget.
The runner also measures the faster engine at its peer's sample size. Only
equal sizes, horizons, seasonal periods, thread counts and hosts are compared.

The accuracy holdout is the final competition horizon. Backtests use five
disjoint test windows and recompute each series' MASE denominator before
each cutoff. The report excludes undefined seasonal scales from the MASE
mean. A backtest reports the entire validation call in the fit column.
The smoke baseline uses four M3 monthly series and two folds.

For a seasonal period of one, MSTL has no seasonal terms. StatsForecast
can reject a short series in SuperSmoother. The runner uses its built-in
fallback with MSTL's own nonseasonal trend forecaster in that case. The
adjusted observations equal the original input. For longer series the
normal decomposition still runs. This rule does not affect the monthly
comparison, which has a period of twelve.

The LightGBM comparison uses 100 trees, seed 82, all known calendar
values, lags 1, 2 and the seasonal period, and a seven-observation rolling
mean of lag 1. Recursive retains the longer of seven observations and the
largest lag. Direct uses origin-relative features so every horizon matches
the MLForecast inputs.

## Verification

Run `python -m benchmarks.verify PATH` on a combined result file. It checks
all planned cells, requires three replicates and compares matched series
counts. The enforced limits are the warm statistical times on M4 monthly,
the daily feature and tabular backtest times, relative MASE on the neural
samples, and 20% above the same-host smoke baseline. The CI smoke job
also times the base revision on the candidate's runner. A first push with
no base revision produces an initial timing artifact.

On a new benchmark machine, first build the previous revision in release
mode on the same host and run `python -m benchmarks smoke --output /tmp/base.json`.
After measuring the candidate, use
`python -m benchmarks.verify target/release-run.json --baseline /tmp/base.json`.

The documentation notebook reads the JSON file listed in
`benchmarks/results/latest.txt`. A full manual run updates that file only
after verification. A single suite produces a workflow artifact. For separate
forecast-vector diagnostics, run `python -m tools.reference.diagnose`
and `python -m tools.reference.neural` in the corresponding environments
with `PYTHONPATH=src`. The [benchmark notebook](../docs/benchmarks/results.ipynb)
describes the statistical and neural holdouts and displays the results.
