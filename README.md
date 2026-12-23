# zukunft

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue)](https://anh0ang.github.io/zukunft/reference/dependencies/)
[![PyPI](https://img.shields.io/pypi/v/zukunft?color=blue)](https://pypi.org/project/zukunft/)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](https://www.apache.org/licenses/LICENSE-2.0)

[Documentation](https://anh0ang.github.io/zukunft/) ·
[Tutorials](https://anh0ang.github.io/zukunft/tutorials/) ·
[Model catalog](https://anh0ang.github.io/zukunft/reference/models/) ·
[API reference](https://anh0ang.github.io/zukunft/reference/api/)

zukunft is a Python library for time series forecasting with [Polars](https://pola.rs/)
and Rust. Keep one or many regularly spaced series in a DataFrame. Compare
models on past forecasts, choose a model for each series, and estimate
prediction intervals.

## Install zukunft

Use Python 3.13 or later. Install the core package with pip or run
`uv add zukunft` in a uv project.

```shell
python -m pip install zukunft
```

The examples below run offline. For interactive charts and regression
models, install `zukunft[gbm,plots]`. See the
[installation guide](https://anh0ang.github.io/zukunft/reference/dependencies/)
for neural networks, pretrained models, and other optional packages.

## Forecast airline traffic

How many passengers will fly in January 1960? The bundled
[AirPassengers dataset](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)
records monthly international passenger counts in thousands. Fit Holt-Winters
through December 1959 and forecast the next 12 months with 80% prediction intervals.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
fc = zk.Forecaster({"holt_winters": zk.models.HoltWinters(season=12)})
forecast = fc.forecast(data.train, h=12, quantiles=zk.interval(0.8))
result = zk.with_actual(forecast, data.panel)
print(result.select("time", "pred", "q0.1", "q0.9", "actual").head(3))
```

| Month | Forecast | Lower limit | Upper limit | Actual |
| --- | ---: | ---: | ---: | ---: |
| January 1960 | 409.7 | 388.3 | 431.1 | 417.0 |
| February 1960 | 390.0 | 367.9 | 412.2 | 391.0 |
| March 1960 | 448.9 | 426.0 | 471.8 | 419.0 |

The model predicts about 410,000 passengers for January. The actual count
falls inside the interval in January and February, then below it in March.
[Check coverage for the full year](https://anh0ang.github.io/zukunft/tutorials/intervals/)
and simulate a range for the annual total.

## Compare models on earlier years

Would repeating the previous year's counts work as well? Backtest both
models on 1957, 1958, and 1959. Each forecast uses only the history
available at the end of the preceding year.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
fc = zk.Forecaster(
    {
        "seasonal": zk.models.SeasonalNaive(season=12),
        "holt_winters": zk.models.HoltWinters(season=12),
    }
)
cv = zk.splits.expanding(h=12, folds=3)
backtest = zk.backtest(fc, data.train, cv)
mae = zk.metrics.mae()
scores = zk.evaluate(backtest, mae, by=["id", "model"])
print(scores.sort("mae"))
print(zk.select(scores, mae, by="id"))
```

Holt-Winters misses by about 25,100 passengers per month on average.
The seasonal baseline misses by about 33,400. With multiple series,
`by="id"` selects a winner for each one. The
[retail backtest](https://anh0ang.github.io/zukunft/tutorials/backtesting/)
shows how to test that strategy on 599 store and product pairs.

## Use your own data

Pass a Polars DataFrame or LazyFrame to `zk.Panel`. Use one row per series
and timestamp. This example uses the full passenger history to forecast
the first quarter of 1961.

```python
import zukunft as zk

rows = zk.datasets.air_passengers().panel.frame
panel = zk.Panel(rows, keys="id", time="time", target="y", freq="1mo")
print(panel.validate())

fc = zk.Forecaster({"holt_winters": zk.models.HoltWinters(season=12)})
print(fc.forecast(panel, h=3))
```

To adapt the example, [map your columns and check the time grid](https://anh0ang.github.io/zukunft/getting-started/your-data/).
For daily store sales, use `keys=["store", "product"]` and `freq="1d"`.

## Explore the library

- [Declare when inputs become available](https://anh0ang.github.io/zukunft/how-to/availability/)
  so forecasts can use planned prices and account for reporting delays.
- [Build lag and rolling features](https://anh0ang.github.io/zukunft/how-to/features/)
  and [train regression models](https://anh0ang.github.io/zukunft/tutorials/tabular/).
- [Reconcile tourism forecasts](https://anh0ang.github.io/zukunft/tutorials/hierarchies/)
  so travel categories add up to the national total.
- [Save fitted models and write forecasts to Parquet](https://anh0ang.github.io/zukunft/how-to/persistence/).
- [Compare runtimes](https://anh0ang.github.io/zukunft/benchmarks/results/)
  with StatsForecast, MLForecast, NeuralForecast, and tsfresh.

## Contribute

See the [contributing guide](https://github.com/AnH0ang/zukunft/blob/main/CONTRIBUTING.md)
for build instructions and the [changelog](https://github.com/AnH0ang/zukunft/blob/main/CHANGELOG.md)
for release notes. zukunft uses the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0).
