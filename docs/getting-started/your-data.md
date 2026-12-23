# Use your own Polars data

A `Panel` describes how to read a Polars `DataFrame` or `LazyFrame`.
Each row represents one observation for one series. For example, a table
of monthly airline traffic can have the following columns.

| Column | Example | Argument | Meaning |
| --- | --- | --- | --- |
| `route` | `"AirPassengers"` | `keys` | Identifies a series |
| `month` | `1959-12-01` | `time` | Places the observation on the time grid |
| `passengers` | `405.0` | `target` | Value to predict, in thousands |

## 1. Map your columns

This example renames the columns of the bundled passenger series so you
can run it offline. To use a Parquet file, replace the assignment to
`rows` with `rows = pl.scan_parquet("traffic.parquet")`. Adjust the column
names and frequency to match your data.

```python
import polars as pl
import zukunft as zk

rows = zk.datasets.air_passengers().panel.frame.rename(
    {"id": "route", "time": "month", "y": "passengers"}
)
panel = zk.Panel(rows, keys="route", time="month", target="passengers", freq="1mo")
print(panel.validate())
```

For the bundled data, the report shows 144 observations, no duplicates,
and no gaps. If a pair of columns identifies a series, pass both names,
such as `keys=["origin", "destination"]`. Each combination of keys and time
must identify one row.

Use `1mo` for calendar months, `1d` for days, `1h` for hours, or `1i` for
consecutive integers. If you see gaps, [restore the missing
timestamps](../how-to/prepare-history.ipynb) before you calculate lags.

## 2. Reserve the last year for testing

Set a cutoff to hide the 1960 counts. Use the training view to inspect
the information available for January. A lag of 1 reads the previous
month. A lag of 12 reads the same month a year earlier.

<!--pytest-codeblocks:cont-->
```python
from datetime import date

train = panel.as_of(date(1959, 12, 1))
features = [zk.lags("passengers", 1, 12)]
january = train.featurize(features).filter(pl.col("month") == date(1960, 1, 1)).collect()
assert january["passengers_lag1"].item() == 405
assert january["passengers_lag12"].item() == 360
print(january)
```

If you have inputs such as planned fares or delayed ticket counts,
[declare when each column is available](../how-to/availability.ipynb).

## 3. Forecast and check the result

Use the seasonal baseline to repeat the previous year's counts.
Join the original observations after forecasting. Set `by="route"`
to calculate mean absolute error (MAE) separately for each series.

<!--pytest-codeblocks:cont-->
```python
fc = zk.Forecaster({"last_year": zk.models.SeasonalNaive(season=12)})
forecast = fc.forecast(train, h=12)
scored = zk.with_actual(forecast, panel)
scores = zk.evaluate(scored, zk.metrics.mae(), by="route")
assert round(scores["mae"].item(), 2) == 47.83
print(scores)
```

For AirPassengers, the forecast misses by about 47,833 passengers per month
on average. To predict future months after you evaluate the model, call
`fc.forecast(panel, h=12)` with the full history.

[Compare several models on earlier periods](../tutorials/backtesting.ipynb)
before you choose one for each series.
