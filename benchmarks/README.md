# Forecast benchmarks

Run [pytest-benchmark](https://pytest-benchmark.readthedocs.io/) from the
repository root with the optimized extension. The smoke suite needs the GBM
and Torch extras. Add `--group reference` for the upstream libraries.

```sh
uv sync --python 3.13 --locked --extra gbm --extra torch --group reference
uv run --no-sync maturin develop --release --locked
just bench
```

`just bench` runs the five smoke cases. It sets `PYTHONHASHSEED=82` and runs
`python -m pytest benchmarks --suite smoke`. A regular `python -m pytest`
collects only `tests/`. To list cases, run one pair, or try a small offline
workload, use the same recipe with a suite name and pytest arguments.

```sh
just bench all --collect-only -q
just bench statistical --dataset m4.monthly --model AutoETS
just bench features --dataset synthetic --library zukunft --sample 8 -k lags
```

The suites are `statistical`, `tabular`, `features`, `backtest`, `neural` and
`smoke`. Use `--sample N` or `--sample full` to override a cohort for
exploration. `--threads N` sets the thread limit for Polars, BLAS, LightGBM,
Numba and CPU training. It defaults to one. Run benchmarks serially.

## Compare revisions

Save a baseline, build the revision to compare in release mode, then run
the same selection on the same machine. The plugin matches pytest IDs,
which include the dataset, model, library, sample and thread count.

```sh
just bench smoke --benchmark-json=target/base.json
# After rebuilding the candidate
just bench smoke --benchmark-compare=target/base.json --benchmark-compare-fail=median:20% --benchmark-json=target/candidate.json
```

The smoke job runs the same tests against both revisions on one runner
and fails when a median rises by more than 20%. A first push without a
base revision produces an initial timing artifact. For local history use
`--benchmark-save=NAME` and `uv run --no-sync pytest-benchmark compare`.

## Release report

```sh
just bench all --benchmark-json=target/release-run.json
just benchmark-check target/release-run.json
```

Each JSON file contains one pytest session. Reusing the path overwrites
the file. The plugin stores the workload in `params.cell`, the sample count,
horizon, season, package versions and forecast scores in `extra_info`, and
the durations in `stats.data`. Use `stats.median` for warm seconds per
operation. `stats.total` sums all the measured rounds.

Each case uses one warmup, then three measured rounds for the competition
suites or 21 for the short smoke cases. Each round starts with an unfitted
model in the same interpreter. Dataset loading, model construction and
accuracy scoring stay outside the timer. A round measures fit plus prediction,
one feature extraction or the complete cross-validation call. Scores come
from the final round.

Both libraries use the largest common cohort from the December 2026 report,
fixed in [the suite definitions](suites/__init__.py). A sample contains the
first eligible series in sorted key order. The smoke suite uses four M3
monthly series and two backtest folds. Neural comparisons use 128 series.
The fixed cohorts replace the old timeout retries. A failed session can be
investigated by rerunning a pytest ID. There is no automatic resume or merge.

The release check requires the planned workloads and round counts. It compares
warm statistical times on M4 monthly, feature and tabular backtest times on
M4 daily, relative neural MASE within 5% and the same-host smoke budget.
To use a baseline from another build on the same host, run
`uv run --no-sync python -m benchmarks.verify target/release-run.json --baseline target/base.json`.

A full manual workflow updates `results/latest.txt` only after verification.
A single suite produces a workflow artifact. The [benchmark notebook](../docs/benchmarks/results.ipynb)
and `just benchmark-check` also read the archived JSON arrays. Those runs
used three fresh processes and recorded separate cold, fit, prediction and
peak memory measurements. The original Apple M2 Pro environments are
recorded in `locks/`. Use the same protocol on both sides when measuring
changes between revisions.

## Forecast accuracy

The holdout is the final competition horizon. Backtests use five disjoint
test windows and recompute each series' MASE denominator before each cutoff.
The report excludes undefined seasonal scales from the MASE mean.

For a seasonal period of one, MSTL has no seasonal terms. StatsForecast
can reject a short series in SuperSmoother. The adapter uses its built-in
fallback with MSTL's own nonseasonal trend forecaster in that case.

The LightGBM comparison uses 100 trees, seed 82, all known calendar
values, lags 1, 2 and the seasonal period, and a seven-observation rolling
mean of lag 1. Recursive retains the longer of seven observations and the
largest lag. Direct uses origin-relative features so every horizon matches
the MLForecast inputs.

For separate forecast-vector diagnostics, run `python -m tools.reference.diagnose`
and `python -m tools.reference.neural` with `PYTHONPATH=src` in the reference
environment.
