# Forecast with zukunft

Start with one long Polars frame. Declare when each column is available,
give the forecasting models names, and evaluate all of them with the same
split and score definitions.

1. [Fit a first forecast](getting-started/first-forecast.ipynb) on the bundled passenger series.
2. [Compare models in a backtest](tutorials/backtesting.ipynb) and select a model for each series.
3. [Explore the model catalogue](reference/models.md) and [forecast schema](reference/schemas.md).
4. [Browse every public feature](reference/index.md) and jump to a working example.

## Read the charts

The tutorials and how-to guides include interactive charts. To run the chart
cells locally, add the `plots` extra to your [installation](reference/dependencies.md),
for example `pip install "zukunft[plots]"`. On forecast charts, a dashed line
shows actual values when available. Shaded bands span the outermost forecast
quantiles. For a single forecast time, vertical bars show the intervals and
diamonds mark the actual values. Hover over a forecast for the exact values.

Try [comparing validation folds](tutorials/backtesting.ipynb),
[tracing a simulated week](tutorials/intervals.ipynb) or
[spotting unusual observations](how-to/detectors.ipynb).
The [plotting guide](how-to/plots.ipynb) shows how to select a series and
customize the charts.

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
- [Rebuild the top three VN1 ensembles](tutorials/vn1.ipynb) and compare them with the submitted forecasts.
- [Understand column availability](explanation/availability.md) before deriving predictors.
- [Build a feature plan](how-to/features.ipynb) with lags, calendars and summaries.
- [Select time-series features](how-to/calculators.ipynb) and [compare outlier detectors](how-to/detectors.ipynb).
- [Prepare incomplete history](how-to/prepare-history.ipynb) and inspect transform state.
- [Choose a statistical model](tutorials/statistical.ipynb) for a daily series.
- [Route series](how-to/routing.ipynb) according to their history.
- [Compare models under asymmetric costs](how-to/scores.ipynb) and [review diagnostic charts](how-to/plots.ipynb).
- [Interpret intervals and trajectories](explanation/uncertainty.md) when forecasting totals.
- [Compare runtimes across libraries and commits](benchmarks/results.md).

Most tutorials run on small panels. The VN1 tutorial uses all 15,053 series
and downloads the competition archive on the first run. The how-to guides
cover specific production tasks. See the [execution model](explanation/execution.md)
for the relationship between cutoff dates, fitting and evaluation.
