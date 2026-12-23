# Forecast time series with zukunft

Use zukunft to forecast one time series or thousands in a Polars DataFrame.
For example, you can predict next month's passenger traffic or choose a
different sales model for each product in a warehouse.

## Make your first forecast

Install the core package with Python 3.13 or later.

```shell
python -m pip install zukunft
```

The [AirPassengers dataset](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)
comes with zukunft. It records international airline traffic in thousands
of passengers. Use the monthly counts through December 1959 to forecast 1960.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
model = zk.models.SeasonalNaive(season=12)
forecast = zk.Forecaster({"last_year": model}).forecast(data.train, h=12)
result = zk.with_actual(forecast, data.panel)
print(result.select("time", "pred", "actual").head(3))
```

The model repeats each month's count from the previous year.
Compare the forecasts with the first three months of 1960.

| Month | Forecast | Actual |
| --- | ---: | ---: |
| January | 360,000 | 417,000 |
| February | 342,000 | 391,000 |
| March | 406,000 | 419,000 |

All three forecasts are low. [Plot the full year and measure the error](getting-started/first-forecast.ipynb),
then [test whether a model with a trend improves the forecast](tutorials/statistical.ipynb).

## Start with your own data

Put each observation on its own row. Identify the series, the time of the
observation, and the value you want to predict. Follow
[Use your own Polars data](getting-started/your-data.md) to check the time
grid and create features without using future observations.

## Find a guide

| Goal | Start here |
| --- | --- |
| Work through a forecasting problem | [Tutorials by dataset](tutorials/index.md) |
| Prepare data, compare forecasts, or reuse a model | [How-to guides](how-to/index.md) |
| Understand training, validation, and testing | [Forecasting workflow](explanation/execution.md) |
| Choose a model or check its inputs | [Model catalog](reference/models.md) |
| Look up a function or a return value | [API reference](reference/api/index.md) and [frame schemas](reference/schemas.md) |
| Compare runtimes across libraries and panel sizes | [Benchmark results](benchmarks/results.md) |
| Install chart or model libraries | [Installation options](reference/dependencies.md) |
