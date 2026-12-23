# Forecast your own Polars data

A [`Panel`](../reference/api/zukunft.md#zukunft.Panel) tells zukunft which
rows belong to the same series, how far apart the observations are, and
which value to predict. You can use a Polars DataFrame or LazyFrame.

## Arrange the observations

Use one row per series and timestamp. Rename any
[reserved columns](../reference/schemas.md#panel-inputs) before you
create the panel. For example, a monthly passenger dataset might have
these columns.

| Column | Example | Argument | Meaning |
| --- | --- | --- | --- |
| `series` | `AirPassengers` | `keys` | The series identifier |
| `month` | `1959-12-01` | `time` | A date, datetime, or integer index |
| `passengers` | `405.0` | `target` | The numeric value to forecast, in thousands here |

For store sales, use `keys=["store", "product"]` to forecast each pair
separately. Set `freq` to the spacing between rows within a series.
For example, use `"1mo"` for monthly data, `"1d"` for daily data, or
`"1i"` for consecutive integers.

## Create and check the panel

Run the following examples in order. The first example renames the columns
in the bundled passenger data so you can test the workflow offline. To use
your own file, replace the assignment to `rows` with
`rows = pl.scan_parquet("passengers.parquet")`. Set the column names and
frequency in `zk.Panel` to match your file. Choose a cutoff, season, and
forecast horizon that fit your data.

```python
from datetime import date

import polars as pl
import zukunft as zk

rows = zk.datasets.air_passengers().panel.frame.rename(
    {"id": "series", "time": "month", "y": "passengers"}
)
panel = zk.Panel(rows, keys="series", time="month", target="passengers", freq="1mo")
print(panel.validate().select("series", "length", "duplicates", "gaps", "off_grid"))
```

The example has 144 observations and no duplicates, gaps, or dates outside
the monthly grid. If you have duplicate timestamps, decide which value
belongs to that period. If dates are missing, [repair the time grid](../how-to/prepare-history.ipynb)
before you calculate lags.

## Reserve a test period

Choose a cutoff that leaves enough observations to test the entire forecast.
Use the same type as your time column. For the passenger data, hide the
12 monthly counts after December 1959.

<!--pytest-codeblocks:cont-->
```python
cutoff = date(1959, 12, 1)
season = 12
horizon = 12
train = panel.as_of(cutoff)
print(train.frame.filter(pl.col(panel.time) > cutoff).head(3).collect())
```

The dates remain in the frame, but `passengers` is null for all of 1960.
If your model uses prices, promotions, or other inputs,
[declare when each column is available](../how-to/availability.ipynb).

## Check a seasonal feature

Inspect the counts a model can use for the same month a year earlier.
For AirPassengers, the first three rows should show 360, 342, and 406.

<!--pytest-codeblocks:cont-->
```python
features = train.featurize([zk.lag(panel.target, season)])
future = features.filter(pl.col(panel.time) > cutoff).head(3).collect()
print(future)
```

## Measure the error

Use a seasonal naive model to repeat those earlier counts. Set `season`
to the length of one cycle and `h` to the number of periods to predict.
The model computes its own lags.

<!--pytest-codeblocks:cont-->
```python
fc = zk.Forecaster({"seasonal": zk.models.SeasonalNaive(season=season)})
forecast = fc.forecast(train, h=horizon)
scored = zk.with_actual(forecast, panel)
print(zk.evaluate(scored, zk.metrics.mae(), by=[*panel.keys, "model"]))
```

The mean absolute error is 47.83 thousand passengers per month. For
multiple series, the result has one row per series and model.

## Forecast beyond the data

After you finish evaluating the model, fit it on the full panel.
The next three predictions cover January through March 1961.

<!--pytest-codeblocks:cont-->
```python
next_quarter = fc.forecast(panel, h=3)
print(next_quarter.select(*panel.keys, panel.time, "pred"))
```

If your series end on different dates, [choose a cutoff for each series](../explanation/availability.md).
To compare models before you choose one, [backtest on earlier dates](../tutorials/backtesting.ipynb).
