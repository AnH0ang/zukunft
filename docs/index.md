# Forecast time series with zukunft

Use zukunft to forecast one or more time series in a Polars DataFrame.
You can compare models on the same dates, choose a model for each series,
and check how often prediction intervals contain the actual values.

## Make a forecast

Install zukunft with Python 3.13 or later.

```shell
python -m pip install zukunft
```

Forecast monthly international airline traffic for 1960. The bundled
[AirPassengers dataset](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)
reserves that year for testing. The seasonal naive model uses the count
from the same month in 1959.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
fc = zk.Forecaster({"seasonal": zk.models.SeasonalNaive(season=12)})
forecast = fc.forecast(data.train, h=12)
result = zk.with_actual(forecast, data.panel)
print(result.select("time", "pred", "actual").head(3))
```

| Month | Forecast (thousands) | Actual (thousands) |
| --- | ---: | ---: |
| January 1960 | 360 | 417 |
| February 1960 | 342 | 391 |
| March 1960 | 406 | 419 |

The forecast falls short by 57,000 passengers in January. Follow the
[first forecast tutorial](getting-started/first-forecast.ipynb) to plot
the full year and measure the average error.

## Choose your next step

| Goal | Start here |
| --- | --- |
| Forecast your own observations | [Use a Polars DataFrame](getting-started/your-data.md) |
| Improve on the seasonal baseline | [Compare statistical models](tutorials/statistical.ipynb) |
| Forecast hundreds of products | [Backtest weekly retail sales](tutorials/backtesting.ipynb) |
| Estimate a range for annual traffic | [Simulate passenger totals](tutorials/intervals.ipynb) |
| Make a total agree with its parts | [Reconcile tourism forecasts](tutorials/hierarchies.ipynb) |
| Train a model with extra inputs | [Build features](how-to/features.ipynb) and [compare regression strategies](tutorials/tabular.ipynb) |

Browse the [tutorials](tutorials/index.md) for worked examples or
[find a how-to guide by task](reference/index.md). For function signatures,
parameters, and return values, see the [API reference](reference/api/index.md).
