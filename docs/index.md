# Forecast with zukunft

Start with one long Polars frame. Declare when each column is available,
give the forecasting models names, and evaluate all of them with the same
split and score definitions.

1. [Fit a first forecast](getting-started/first-forecast.ipynb) on the bundled passenger series.
2. [Compare models in a backtest](tutorials/backtesting.ipynb) and select a model for each series.
3. [Explore the model catalogue](reference/models.md) and [forecast schema](reference/schemas.md).
4. [Browse every public feature](reference/index.md) and jump to a working example.

## Technical details

[Trace a forecast from input rows to scores](technical/index.md). Follow
how the [forecaster binds and fits models](technical/forecaster.md), which
observations [lag and window expressions](technical/features.md) can read,
and how [Polars passes series to Rust](technical/kernels.md). The
[prediction guide](technical/prediction.md) explains how fitted state
becomes point forecasts, intervals and simulated paths.

## Plan a forecast

- [Choose dependencies](reference/dependencies.md) for a model family.
- [Inspect a dataset](how-to/datasets.ipynb) and keep its evaluation period fixed.
- [Understand column availability](explanation/availability.md) before deriving predictors.
- [Build a feature plan](how-to/features.ipynb) with lags, calendars and summaries.
- [Select time-series features](how-to/calculators.ipynb) and [compare outlier detectors](how-to/detectors.ipynb).
- [Prepare incomplete history](how-to/prepare-history.ipynb) and inspect transform state.
- [Choose a statistical model](tutorials/statistical.ipynb) for a daily series.
- [Route series](how-to/routing.ipynb) according to their history.
- [Compare models under asymmetric costs](how-to/scores.ipynb) and [review diagnostic charts](how-to/plots.ipynb).
- [Interpret intervals and trajectories](explanation/uncertainty.md) when forecasting totals.

The [verification report](development/verification.md) lists the available benchmarks and known limitations.

The tutorials run on small panels. The how-to guides cover specific production
tasks. See the [execution model](explanation/execution.md) for the relationship
between cutoff dates, fitting and evaluation.
