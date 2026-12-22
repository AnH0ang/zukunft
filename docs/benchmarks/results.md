---
hide:
  - navigation
  - toc
---

# Benchmarks

Compare zukunft with four libraries on the same data. The chart opens with
AutoTheta forecasts for 100 series. Choose **commit** on the x-axis to
see changes over time, or [view all measurements](../asv/#/summarylist).

| Library | Compare with zukunft |
| --- | --- |
| StatsForecast | [SeasonalNaive forecasts](../asv/#forecasting.Forecast.time_forecast?x-axis=library&p-model=%27SeasonalNaive%27), [AutoTheta forecasts](../asv/#forecasting.Forecast.time_forecast?x-axis=library&p-model=%27AutoTheta%27), [peak memory](../asv/#forecasting.Forecast.peakmem_forecast?x-axis=library) and [backtests](../asv/#forecasting.Forecast.time_backtest?x-axis=library) |
| MLForecast | [Lag and rolling features](../asv/#features.Features.time_lags?x-axis=library) and [recursive LightGBM forecasts](../asv/#forecasting.LightGBM.time_forecast?x-axis=library) |
| NeuralForecast | [NHITS training and prediction](../asv/#neural.Neural.time_forecast?x-axis=library) |
| tsfresh | [Ten summary statistics per series](../asv/#features.Summaries.time_minimal?x-axis=library) |

<iframe src="../asv/#forecasting.Forecast.time_forecast?x-axis=library&amp;p-model=%27AutoTheta%27&amp;p-series=100" title="ASV comparison of zukunft and StatsForecast" width="100%" height="670" style="border: 0"></iframe>

## What the benchmarks measure

Each pair uses the same seeded series of 365 daily observations with a
weekly cycle. The runs use one thread. ASV installs the comparison libraries
from each revision's `pyproject.toml` and times the operations after input
preparation.
Peak memory covers the whole process, including imports and setup.

- **Forecasts** fit on the first 351 days and predict the final 14 days.
  Statistical models and LightGBM use 10 and 100 series. Backtests refit
  on three expanding windows with disjoint 14-day test periods.
- **LightGBM** uses 100 trees and lags of 1, 7, 14 and 28 days. The feature
  benchmark computes those lags and a seven-day mean of the previous values.
  Feature generation and summary statistics use 10 and 1,000 series.
- **NHITS** trains on 10 series for 20 CPU updates with a 28-day context
  and 32 windows per batch.

[Run the benchmarks](https://github.com/AnH0ang/zukunft/blob/main/benchmarks/README.md)
to measure another revision or compare commits.
