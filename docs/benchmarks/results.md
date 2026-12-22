---
hide:
  - navigation
  - toc
---

# Benchmarks

[Open the CodSpeed dashboard](https://app.codspeed.io/AnH0ang/zukunft)
to compare runtimes across commits. To compare two
libraries, select the same operation, model and series count for each.

| Library | Compare with zukunft |
| --- | --- |
| StatsForecast | SeasonalNaive and AutoTheta forecasts (`test_forecast`) and backtests (`test_backtest`) |
| MLForecast | Lag and rolling features (`test_lags`) and recursive LightGBM forecasts (`test_lightgbm`) |
| NeuralForecast | NHITS training and prediction (`test_nhits`) |
| tsfresh | Ten summary statistics per series (`test_minimal`) |

## What the benchmarks measure

Each pair uses the same seeded series of 365 daily observations with a
weekly cycle. The runs use one thread, the release extension and the
library versions in each commit's `uv.lock`. Each test prepares its inputs
before measuring the operation once, with no warm-up. CodSpeed records
[elapsed time](https://codspeed.io/docs/instruments/walltime) on a shared
GitHub Actions runner. Check trends across commits because a single timing
can vary with runner load.

- **Forecasts** fit on the first 351 days and predict the final 14 days.
  Statistical models and LightGBM use 10 and 100 series. Backtests refit
  on three expanding windows with disjoint 14-day test periods.
- **LightGBM** uses 100 trees and lags of 1, 7, 14 and 28 days. The feature
  benchmark computes those lags and a seven-day mean of the previous values.
  Feature generation and summary statistics use 10 and 1,000 series.
- **NHITS** trains on 10 series for 20 CPU updates with a 28-day context
  and 32 windows per batch.

## Tabular performance across commits

Run `just benchmark -k tabular` to measure the following zukunft workloads.

- **Feature plans** compute three rolling windows, combine feature scopes,
  or scale eight lags on 10 and 1,000 series.
- **Tabular forecasts** use a dummy regressor to isolate the cost of Direct,
  Recursive and MultiOutput on the same panel sizes. Separate LightGBM runs
  fit 100 trees on 100 series with rolling features and scaling. Direct uses
  two seven-day blocks.
- **Inverse transforms** restore 28 days of forecasts for 1,000 series after
  rolling scaling or seasonal differencing. The in-sample case reverses
  weekly differencing over the full panel of 256 series.

[Run the benchmarks locally](https://github.com/AnH0ang/zukunft/tree/main/tests/benchmarks)
to measure elapsed time on your hardware with pytest-benchmark.
