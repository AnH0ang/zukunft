---
hide:
  - navigation
  - toc
---

# Benchmarks

Each time is the median for the entire panel, measured on an Apple M2 Pro
with Python 3.13 and one thread. Lower is faster.

## Library comparisons

| Workload | Series | zukunft | Other library |
| --- | ---: | ---: | --- |
| `SeasonalNaive` forecast | 10 | 3.22 ms | 0.51 ms (StatsForecast) |
| `SeasonalNaive` forecast | 100 | 4.27 ms | 1.35 ms (StatsForecast) |
| `SeasonalNaive` backtest | 10 | 9.62 ms | 0.93 ms (StatsForecast) |
| `SeasonalNaive` backtest | 100 | 12.3 ms | 3.93 ms (StatsForecast) |
| `AutoTheta` forecast | 10 | 32.8 ms | 444 ms (StatsForecast) |
| `AutoTheta` forecast | 100 | 256 ms | 3,548 ms (StatsForecast) |
| `AutoTheta` backtest | 10 | 90.9 ms | 1,122 ms (StatsForecast) |
| `AutoTheta` backtest | 100 | 764 ms | 10,166 ms (StatsForecast) |
| Recursive LightGBM forecast | 10 | 28.1 ms | 32.8 ms (MLForecast) |
| Recursive LightGBM forecast | 100 | 98.2 ms | 103 ms (MLForecast) |
| Four lags and a rolling mean | 10 | 0.68 ms | 1.06 ms (MLForecast) |
| Four lags and a rolling mean | 1,000 | 9.54 ms | 10.3 ms (MLForecast) |
| NHITS training and prediction | 10 | 116 ms | 125 ms (NeuralForecast) |
| Ten summary statistics per series | 10 | 0.20 ms | 0.87 ms (tsfresh) |
| Ten summary statistics per series | 1,000 | 14.4 ms | 55.7 ms (tsfresh) |

Each pair uses the same synthetic data with 365 daily observations per series
and a weekly cycle. Forecasts train on the first 351 days and predict the last
14. Backtests refit on three expanding windows with nonoverlapping 14-day
test periods.

LightGBM uses 100 trees and lags of 1, 7, 14, and 28 days. The feature
benchmark adds a seven-day rolling mean to those lags. NHITS runs on CPU
with 20 updates, a 28-day context, and 32 windows per batch.

## Forecasting tasks

| zukunft task | 10 series | 100 series | 1,000 series |
| --- | ---: | ---: | ---: |
| Validate the time grid and series coverage | 1.23 ms | — | 19.7 ms |
| Mask the holdout at the cutoff | 0.30 ms | 1.20 ms | — |
| Generate 8 lags | 0.73 ms | — | 5.27 ms |
| Generate 32 lags | 1.55 ms | — | 18.0 ms |
| Fit `Naive` and `SeasonalNaive` together | 2.15 ms | 3.81 ms | — |
| Predict with 80% intervals | 2.37 ms | 4.68 ms | — |
| Score three folds with MAE, RMSE, and seasonal MASE | 1.32 ms | 4.35 ms | — |

A dash means the benchmark skips that panel size.

## Reproduce the results

This run used the release build at
[`cdbc252`](https://github.com/AnH0ang/zukunft/commit/cdbc2520074a4edddf09ea192f191e6402e182b5)
and the versions in `uv.lock`. Timings exclude data generation, format
conversions, and output checks.

[Run the benchmarks locally](https://github.com/AnH0ang/zukunft/tree/main/tests/benchmarks)
or [compare commits on CodSpeed](https://app.codspeed.io/AnH0ang/zukunft).
CodSpeed runs on shared GitHub Actions runners, so times can differ.
