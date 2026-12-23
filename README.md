# zukunft

Forecast time series in Python with Polars and Rust.

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://anh0ang.github.io/zukunft/reference/dependencies/)
[![PyPI](https://img.shields.io/pypi/v/zukunft?color=blue)](https://pypi.org/project/zukunft/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

[Documentation](https://anh0ang.github.io/zukunft/) ·
[Model catalog](https://anh0ang.github.io/zukunft/reference/models/) ·
[API reference](https://anh0ang.github.io/zukunft/reference/api/) ·
[Benchmarks](https://anh0ang.github.io/zukunft/benchmarks/results/)

zukunft fits forecasting models to regularly spaced observations in a
Polars DataFrame. Use one model per series or train a shared model across
series. Compare forecasts on the same dates and select a model for each
product, location, or other series.

## Install zukunft

Use Python 3.13 or later. Install with pip or run `uv add zukunft` in a uv project.

```shell
python -m pip install zukunft
```

The examples below run offline. For interactive charts and LightGBM,
install `zukunft[gbm,plots]`. See the [installation guide](https://anh0ang.github.io/zukunft/reference/dependencies/)
for additional model libraries.

## Forecast airline traffic

The bundled [AirPassengers dataset](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)
records monthly international passenger counts in thousands. Fit Holt-Winters
through December 1959. Predict the next 12 months with 80% prediction intervals.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
fc = zk.Forecaster({"holt_winters": zk.models.HoltWinters(season=12)})
forecast = fc.forecast(data.train, h=12, quantiles=zk.interval(0.8))
scored = zk.with_actual(forecast, data.panel)
print(scored.select("time", "pred", "q0.1", "q0.9", "actual").head(3))
```

| Month | Forecast | Lower bound | Upper bound | Actual |
| --- | ---: | ---: | ---: | ---: |
| January 1960 | 410 | 388 | 431 | 417 |
| February 1960 | 390 | 368 | 412 | 391 |
| March 1960 | 449 | 426 | 472 | 419 |

The table rounds each count to the nearest thousand passengers. January's
417,000 passengers fall inside the interval. March's 419,000 fall below it.

## Compare models before you choose one

Does Holt-Winters improve on repeating last year's counts? Test both models
on 1957, 1958, and 1959. Each fold uses only earlier observations. Keep
1960 out of model selection.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
fc = zk.Forecaster(
    {
        "last_year": zk.models.SeasonalNaive(season=12),
        "holt_winters": zk.models.HoltWinters(season=12),
    }
)
cv = zk.splits.expanding(h=data.h, folds=3)
backtest = zk.backtest(fc, data.train, cv)
mae = zk.metrics.mae()
scores = zk.evaluate(backtest, mae, by=["id", "model"])
best = zk.select(scores, mae, by="id")
print(scores.sort("mae"))

future = fc.forecast(data.train, h=data.h)
chosen = future.join(best, on=["id", "model"], how="semi")
print(zk.evaluate(zk.with_actual(chosen, data.panel), mae))
```

Holt-Winters reduces the mean absolute error (MAE) on the validation years
from about 33,400 to 25,100 passengers per month. Its MAE on the 1960 test
set is about 23,500 passengers. The [backtesting tutorial](https://anh0ang.github.io/zukunft/tutorials/backtesting/)
uses the same procedure to choose a model for each of four hourly series.

## Build features with Polars

Use the training view to inspect predictors for January 1960. A rolling
average that starts at lag 1 uses only earlier months.

```python
import polars as pl
import zukunft as zk

train = zk.datasets.air_passengers().train
last_month = zk.lag("y", 1)
features = [last_month, zk.lag("y", 12), last_month.rolling_mean(3).alias("mean_3mo")]
january = train.featurize(features).filter(pl.col("time") > train.cutoff).head(1).collect()
assert january["y_lag1"].item() == 405
assert january["y_lag12"].item() == 360
print(january)
```

The most recent month had 405,000 passengers. The same month a year earlier
had 360,000. To use your own series identifiers and dates, [create a panel
from a Polars frame](https://anh0ang.github.io/zukunft/getting-started/your-data/).

## Explore the documentation

- [Make a first forecast](https://anh0ang.github.io/zukunft/getting-started/first-forecast/) and plot it against the observations.
- [Find equivalents for sktime, statsmodels, and Nixtla forecasts](https://anh0ang.github.io/zukunft/reference/forecasting-libraries/).
- [Compare direct and recursive LightGBM forecasts](https://anh0ang.github.io/zukunft/tutorials/tabular/) on M4 Hourly.
- [Train a quantile network](https://anh0ang.github.io/zukunft/tutorials/neural/) and measure coverage.
- [Reconcile tourism forecasts](https://anh0ang.github.io/zukunft/tutorials/hierarchies/) so travel purposes add up to the national total.
- [Test retail price plans](https://anh0ang.github.io/zukunft/tutorials/scenarios/) and [rebuild VN1 ensembles](https://anh0ang.github.io/zukunft/tutorials/vn1/).
- [Save a fitted model and scan predictions](https://anh0ang.github.io/zukunft/how-to/persistence/) in Parquet files.

## Contribute

See the [contributing guide](CONTRIBUTING.md) to build the package, run tests,
and update documentation. The [changelog](CHANGELOG.md) lists release changes.

## License

zukunft is available under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
