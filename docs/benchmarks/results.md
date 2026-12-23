---
hide:
  - navigation
---

# Benchmarks

On 100 series, zukunft finished the AutoTheta backtest in **0.70 seconds**
and StatsForecast took **10.55 seconds**. StatsForecast was faster on the
SeasonalNaive backtest, taking **4.21 ms** to zukunft's **13.91 ms**.

The tables show median times per call from the last of three local runs of
[`ca2a2a7`](https://github.com/AnH0ang/zukunft/commit/ca2a2a74c09ee9c11350581e2b4de78ca0961315)
on December 23, 2026. The run used an Apple M2 Pro, macOS 27.0.1, Python
3.13.12, and a release build with one thread.

## Library comparisons

**Speedup** is the other library's median time divided by zukunft's.
Values above 1× favor zukunft. Values below 1× favor the other library.
**Difference** is zukunft's time minus the other library's time.
**Change** expresses that difference as a percentage of the other time.
All calculations use unrounded medians.

Timings varied across runs. For example, on 10 series, zukunft built lag
features faster than MLForecast in two runs and slower in one.

### 10 series

| Workload | Compared with | zukunft (ms) | Other (ms) | Difference (ms) | Change | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AutoTheta backtest | StatsForecast | 90.93 | 1,185.84 | -1,094.91 | -92.3% | 13.04× |
| AutoTheta forecast | StatsForecast | 31.29 | 391.91 | -360.62 | -92.0% | 12.52× |
| Ten summary statistics | tsfresh | 0.201 | 0.871 | -0.670 | -76.9% | 4.34× |
| Four lags and a rolling mean | MLForecast | 0.681 | 1.24 | -0.563 | -45.2% | 1.83× |
| LightGBM forecast | MLForecast | 31.38 | 37.13 | -5.74 | -15.5% | 1.18× |
| NHITS forecast | NeuralForecast | 114.67 | 126.83 | -12.16 | -9.6% | 1.11× |
| SeasonalNaive forecast | StatsForecast | 3.22 | 0.497 | 2.72 | +547.5% | 0.15× |
| SeasonalNaive backtest | StatsForecast | 9.65 | 0.944 | 8.70 | +921.4% | 0.10× |

### 100 series

| Workload | Compared with | zukunft (ms) | Other (ms) | Difference (ms) | Change | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| AutoTheta forecast | StatsForecast | 245.06 | 3,740.16 | -3,495.10 | -93.4% | 15.26× |
| AutoTheta backtest | StatsForecast | 700.29 | 10,551.97 | -9,851.67 | -93.4% | 15.07× |
| LightGBM forecast | MLForecast | 99.09 | 101.90 | -2.81 | -2.8% | 1.03× |
| SeasonalNaive backtest | StatsForecast | 13.91 | 4.21 | 9.71 | +230.8% | 0.30× |
| SeasonalNaive forecast | StatsForecast | 4.71 | 1.26 | 3.45 | +273.7% | 0.27× |

### 1,000 series

| Workload | Compared with | zukunft (ms) | Other (ms) | Difference (ms) | Change | Speedup |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Ten summary statistics | tsfresh | 13.82 | 57.32 | -43.50 | -75.9% | 4.15× |
| Four lags and a rolling mean | MLForecast | 10.60 | 10.72 | -0.126 | -1.2% | 1.01× |

## Forecasting tasks

| Task | 10 series (ms) | 100 series (ms) | 1,000 series (ms) |
| --- | ---: | ---: | ---: |
| Fit both models | 2.39 | 4.09 | — |
| Predict with 80% intervals | 2.75 | 4.60 | — |
| Score three folds | 1.46 | 4.03 | — |
| Validate the panel | 0.994 | — | 19.16 |
| Build 8 lags | 0.647 | — | 5.32 |
| Build 32 lags | 1.40 | — | 18.79 |
| Hide the holdout | 0.341 | 1.24 | — |

A dash means the suite skips that panel size. Validation checks the time grid
and series coverage. Masking collects the history with the last 14 days hidden.
The lag benchmarks collect consecutive lags for each series.

Fitting trains `Naive` and `SeasonalNaive` together. Prediction starts with
both models already fitted. Scoring computes MAE, RMSE, and seasonal MASE
by series and model from three folds of saved predictions.

## Benchmark setup

Each series has 365 daily observations, a weekly cycle, a trend, and noise
(seed 82). Both libraries receive the same data. The timer excludes data
generation, input conversion, and output checks. It includes collecting
lazy queries.

- **Forecasts** fit on the first 351 days and predict the final 14 days.
  Backtests refit on three expanding windows with disjoint 14-day test periods.
- **LightGBM** uses 100 trees and predicts recursively with lags of 1, 7, 14,
  and 28 days. The feature benchmark adds a seven-day mean of prior values.
- **NHITS** trains on the CPU for 20 updates with a 28-day context and 32
  windows per batch.

For every forecast and backtest, the suite checks that predictions are
finite and cover the expected series and dates. In all 11 pairs, mean absolute
error (MAE) and root mean squared error (RMSE) matched to six decimal places.

## Reproduce the results

From the repository root, run the [benchmark suite](https://github.com/AnH0ang/zukunft/tree/main/tests/benchmarks)
with the dependencies pinned in `uv.lock`.

```shell
uv sync --locked --no-install-project --group benchmark
just build-release
just benchmark --benchmark-json=results.json
```

Use `stats.median` in the JSON report for seconds per call and `extra_info`
for forecast errors. Each case runs for at least three timed rounds.

For changes across commits, use the [CodSpeed dashboard](https://app.codspeed.io/AnH0ang/zukunft).
CodSpeed measures [wall time](https://codspeed.io/docs/instruments/walltime)
after warm-up on shared GitHub Actions runners. Compare runs on the same
hardware and look for changes that persist across commits.
