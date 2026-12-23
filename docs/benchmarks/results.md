---
hide:
  - navigation
  - toc
---

# Benchmarks

The [CodSpeed dashboard](https://app.codspeed.io/AnH0ang/zukunft) tracks
individual zukunft operations under `tasks` on pull requests and pushes to
`main`. Choose `comparisons` for the weekly runs that time different libraries
on the same panels. You can also run either suite on demand.

## Library comparisons

| Library | Workload | Series |
| --- | --- | --- |
| StatsForecast | `SeasonalNaive` and `AutoTheta` forecasts and expanding backtests | 10, 100 |
| MLForecast | Recursive LightGBM forecasts with 100 trees | 10, 100 |
| MLForecast | Four lags and a rolling mean | 10, 1,000 |
| NeuralForecast | NHITS training and prediction on CPU | 10 |
| tsfresh | Ten summary statistics per series | 10, 1,000 |

Each pair uses the same seeded panel of 365 daily observations per series with
a weekly cycle. Forecasts train on the first 351 days and predict the final 14.
Backtests refit on three expanding windows with disjoint 14-day test periods.
Each forecast must cover the expected series and dates with finite predictions.

LightGBM uses lags of 1, 7, 14, and 28 days. The feature benchmark adds a
seven-day mean of prior values. NHITS uses 20 updates, a 28-day context,
and 32 windows per batch.

## Forecasting tasks

| Task | Timed operation | Series |
| --- | --- | --- |
| Panel validation | Check the time grid and series coverage | 10, 1,000 |
| Cutoff masking | Materialize the history with the holdout hidden | 10, 100 |
| Feature generation | Build and collect 8 or 32 consecutive lags | 10, 1,000 |
| Feature plans | Collect three trailing means, a mix of window, history and cross-series features, or eight rolling-scaled lags | 10, 1,000 |
| Categorical encoding | Write 32 indicator columns and a numeric column into an estimator matrix | 10, 1,000 |
| Tabular forecasts | Fit and predict with Direct, Recursive and MultiOutput using per-series scaling, lags and Fourier terms | 10, 100 |
| Recursive prediction | Feed predictions into seven-day mean and maximum features for 14 steps | 10, 100 |
| Transform fitting | Apply a log transform, weekly differencing and per-series scaling | 10, 100 |
| Transform inversion | Restore forecasts after weekly differencing or 28-day rolling scaling | 10, 100 |
| Tabular LightGBM | Train 100 trees per fit using Recursive or two seven-day Direct blocks | 100 |
| Fitting | Fit `Naive` and `SeasonalNaive` together | 10, 100 |
| Prediction | Generate forecasts with 80% intervals from a fitted model pair | 10, 100 |
| Evaluation | Compute MAE, RMSE, and seasonal MASE by series and model over three folds | 10, 100 |

Run `just benchmark -k 'tasks and tabular'` to focus on feature construction,
transforms and tabular estimation. The lightweight estimator copies the
first lag so the timings isolate data preparation and forecast assembly.
The LightGBM cases add a seven-day rolling mean and include tree training.
They run when LightGBM is installed.

## Interpret the results

The [benchmark command](https://github.com/AnH0ang/zukunft/tree/main/tests/benchmarks)
uses one thread, the release extension, and the versions in `uv.lock`. Input
generation, format conversions, and output checks happen outside the timer.
CodSpeed measures [wall time](https://codspeed.io/docs/instruments/walltime)
after warm-up. The GitHub Actions job summary shows the CPU model, median
time per call and the range from the 25th to the 75th percentile. A wide
range signals noisy measurements. Compare runs on the same CPU model and
look for changes that persist across runs.
