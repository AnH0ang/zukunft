# zukunft

**Time series forecasting with Polars and Rust**

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://anh0ang.github.io/zukunft/reference/dependencies/)
[![PyPI](https://img.shields.io/pypi/v/zukunft?color=blue)](https://pypi.org/project/zukunft/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

[Documentation](https://anh0ang.github.io/zukunft/) ·
[Model catalogue](https://anh0ang.github.io/zukunft/reference/models/) ·
[API reference](https://anh0ang.github.io/zukunft/reference/api/) ·
[Benchmarks](https://anh0ang.github.io/zukunft/benchmarks/results/)

---

**zukunft** is a Python library for **panel forecasting** with [Polars](https://pola.rs/).
Keep many regularly spaced time series in one DataFrame, compare models on the
same dates, and choose the best model for each series.

## Highlights

- **Fit local and global models.** Run [AutoARIMA](https://anh0ang.github.io/zukunft/tutorials/statistical/)
  on each series or train one [LightGBM model](https://anh0ang.github.io/zukunft/tutorials/tabular/) across all series.
- **Control what a forecast can see.** [Label inputs](https://anh0ang.github.io/zukunft/explanation/availability/)
  such as planned prices (`known`), foot traffic (`observed`), and store locations (`static`).
- **Build features with Polars.** Combine lags, rolling averages, Fourier terms, and
  [time series summaries](https://anh0ang.github.io/zukunft/how-to/calculators/) in lazy expressions.
- **Backtest on expanding or sliding windows.** [Score models](https://anh0ang.github.io/zukunft/how-to/scores/)
  by series, forecast step, or fold with metrics such as MAE, MASE, and interval coverage.
- **Quantify uncertainty.** Calibrate [prediction intervals](https://anh0ang.github.io/zukunft/tutorials/intervals/)
  or simulate daily sales to estimate the distribution of weekly totals.
- **Forecast across a hierarchy.** [Reconcile forecasts](https://anh0ang.github.io/zukunft/tutorials/hierarchies/)
  so store sales add up to regional and national totals.

## Getting started

Install `zukunft` on Python 3.13 or later with [uv](https://docs.astral.sh/uv/) or pip.

```shell
# With uv
uv add zukunft

# Or with pip
python -m pip install zukunft
```

All examples run offline with the core package. For gradient boosting and
interactive charts, run `uv add "zukunft[gbm,plots]"`. See the
[optional dependencies](https://anh0ang.github.io/zukunft/reference/dependencies/)
for neural networks, pretrained models, tuning, and holiday features.

### Forecast monthly passenger traffic

The bundled [AirPassengers dataset](https://anh0ang.github.io/zukunft/getting-started/first-forecast/)
reports monthly counts in thousands. Fit Holt-Winters through December 1959
and forecast all of 1960 with 80% prediction intervals.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
fc = zk.Forecaster({"holt_winters": zk.models.HoltWinters(season=12)})
forecast = fc.forecast(data.train, h=12, quantiles=zk.interval(0.8))
print(forecast.select("time", "pred", "q0.1", "q0.9").head(3))
```

For January, the model predicts about **410,000 passengers** (`pred`).
The interval runs from 388,000 (`q0.1`) to 431,000 (`q0.9`).

### Choose a model for each series

To forecast next Monday, should you repeat last Monday's sales or average the
last four Mondays? Compare both rules on four synthetic daily series.
With `h=7`, `data.train` hides the last week of sales for each series.

```python
import zukunft as zk

data = zk.datasets.synthetic(n_series=4, length=90, h=7, seed=42)
models = {
    "last_week": zk.models.SeasonalNaive(season=7),
    "four_weeks": zk.models.SeasonalWindowAverage(season=7, window=4),
}
fc = zk.Forecaster(models)

# Backtest on three earlier weeks, expanding the training history each time.
cv = zk.splits.expanding(h=data.h, folds=3)
backtest = zk.backtest(fc, data.train, cv)

# Pick the model with the lowest mean absolute error for each series.
mae = zk.metrics.mae()
scores = zk.evaluate(backtest, mae, by=["id", "model"])
best = zk.select(scores, mae, by="id")
print(best)

# Forecast the held-out week with 80% prediction intervals.
quantiles = zk.interval(0.8)
forecast = fc.forecast(data.train, h=data.h, quantiles=quantiles)
chosen = forecast.join(best, on=["id", "model"], how="semi")

# Check the selected forecasts against the actual sales.
results = zk.with_actual(chosen, data.panel)
print(zk.evaluate(results, [mae, zk.metrics.coverage(*quantiles)], by=None))
```

The four-week average wins for series `0`. Repeating last week's sales works
better for the other three. In the final week, the mean absolute error is
**1.37** and the 80% intervals contain **22 of 28** observations.

See the [backtesting tutorial](https://anh0ang.github.io/zukunft/tutorials/backtesting/)
to plot each fold and combine forecasts.

### Build features from a Polars frame

Start with one row per store per day. Each store plans promotions in advance
and reports sales at the end of the day. Use `as_of(3)` to see
which inputs are available after day 3.

```python
import polars as pl
import zukunft as zk

sales = pl.LazyFrame(
    {
        "store": ["A"] * 4 + ["B"] * 4,
        "day": [1, 2, 3, 4] * 2,
        "units": [10, 12, 14, 20, 6, 9, 12, 8],
        "promo": [False, False, False, True, False, False, False, False],
    }
)
panel = zk.Panel(sales, keys="store", time="day", freq="1i", target="units", known="promo")

yesterday = zk.lag("units", 1)
features = [yesterday, yesterday.rolling_mean(3).alias("mean_3d")]
rows = panel.as_of(3).featurize(features)
print(rows.filter(pl.col("day") == 4).collect())
```

| store | day | promo | units_lag1 | mean_3d |
| --- | ---: | :---: | ---: | ---: |
| A | 4 | true | 14 | 12.0 |
| B | 4 | false | 12 | 9.0 |

Day 4's promotion is visible. Each store's average uses only its sales on
days 1 through 3. If your time column contains dates, use `freq="1d"` for
daily data. The [feature guide](https://anh0ang.github.io/zukunft/how-to/features/)
shows how to train a regression model with these expressions.

## Resources

- [Compare runtimes](https://anh0ang.github.io/zukunft/benchmarks/results/)
  with StatsForecast, MLForecast, NeuralForecast, and tsfresh on CodSpeed or locally.
- [Process large panels](https://anh0ang.github.io/zukunft/technical/lifecycle/) with
  `ZUKUNFT_BATCH_SIZE` (default 4,096 series). Pass a directory to `sink=` to
  write Parquet files and return a lazy scan. Some models still need the full panel in memory.
- [Save and reload fitted models](https://anh0ang.github.io/zukunft/how-to/persistence/).
  Load only trusted directories because saved models can contain Python pickle files.
  [Pretrained models](https://anh0ang.github.io/zukunft/reference/dependencies/#pretrained-models) can download weights for local inference.
- [Build from source](https://anh0ang.github.io/zukunft/development/#contributing)
  with Rust and `uv sync --locked`. The repository includes a [contributing guide](https://github.com/AnH0ang/zukunft/blob/main/CONTRIBUTING.md)
  and a [changelog](https://github.com/AnH0ang/zukunft/blob/main/CHANGELOG.md).

## License

zukunft is available under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
