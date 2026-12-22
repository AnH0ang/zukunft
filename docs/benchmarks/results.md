---
hide:
  - navigation
  - toc
---

# Benchmarks

[View results on CodSpeed](https://app.codspeed.io/AnH0ang/zukunft).
For a comparison, choose the same operation, model and number of series
for both libraries. For example, compare `test_forecast[zukunft-AutoTheta-100]`
with `test_forecast[StatsForecast-AutoTheta-100]`.

| Library | Compare with zukunft |
| --- | --- |
| StatsForecast | SeasonalNaive and AutoTheta forecasts and expanding-window backtests |
| MLForecast | Lag and rolling features, recursive LightGBM forecasts |
| NeuralForecast | NHITS training and prediction |
| tsfresh | Ten summary statistics per series |

## Run locally

From the repository root, install the comparison libraries and build the
optimized Rust extension. Skip the first command if you already ran `just sync`.

```sh
uv sync --locked --no-install-project --group benchmark --extra gbm --extra torch
just build-release
just benchmark
```

`just benchmark` runs pytest-benchmark in
[`tests/benchmarks/`](https://github.com/AnH0ang/zukunft/tree/main/tests/benchmarks).
Use `just benchmark -k AutoTheta` to select cases, or
`just benchmark --benchmark-disable` to run each case once without timing it.
The regular test suite skips this directory.

## Track changes on CodSpeed

The **CodSpeed Benchmarks** workflow runs the same tests with
`pytest-codspeed`. It uploads CPU simulation and memory measurements to
CodSpeed. Pushes to `main` establish the baseline for pull requests.
You can also run the workflow manually from GitHub Actions.

`just benchmark --codspeed` checks the integration locally and measures
elapsed time. Only the CI workflow uploads results. Compare local timings
on the same machine and use the CodSpeed history for simulated CPU time
and peak memory.

## What the benchmarks measure

Each pair uses the same seeded series of 365 daily observations with a
weekly cycle. The runs use one thread and the library versions in each
commit's `uv.lock`. Data generation and result checks happen outside the
measured operation.

- **Forecasts** fit on the first 351 days and predict the final 14 days.
  Statistical models and LightGBM use 10 and 100 series. Backtests refit
  on three expanding windows with disjoint 14-day test periods.
- **LightGBM** uses 100 trees and lags of 1, 7, 14 and 28 days. The feature
  benchmark computes those lags and a seven-day mean of the previous values.
  Feature generation and summary statistics use 10 and 1,000 series.
- **NHITS** trains on 10 series for 20 CPU updates with a 28-day context
  and 32 windows per batch.
