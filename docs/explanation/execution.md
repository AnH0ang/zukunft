# Forecasting workflow

A forecast answers a question about a specific point in time. For example,
what could you predict about 1960 with passenger counts through December
1959? The cutoff tells zukunft which observations you had when you made
the forecast.

## Training, validation, and testing

The [airline tutorial](../tutorials/statistical.ipynb) uses the same
12-month horizon for model selection and for the final test.

| Purpose | Last month available for training | Months to predict |
| --- | --- | --- |
| Validation fold 1 | December 1956 | January through December 1957 |
| Validation fold 2 | December 1957 | January through December 1958 |
| Validation fold 3 | December 1958 | January through December 1959 |
| Final test | December 1959 | January through December 1960 |

In each fold, the training period expands by one year. An observation can
be a validation outcome in one fold and a training input in the next.
Predictions for 1957, for example, use data through 1956. Predictions for
1958 can use the actual counts for 1957.

A backtest repeats the forecast at earlier cutoffs. The validation errors
help you select a model. Using those same errors to report its accuracy
can give an optimistic estimate. A separate test period shows how the
choice performs on observations that played no part in selection.

A sliding window keeps a fixed amount of history. A gap skips the first
few forecast steps when you calculate scores. The stride sets the distance
between cutoffs. If the stride is shorter than the horizon, several forecasts
can refer to the same date. The [backtesting tutorial](../tutorials/backtesting.ipynb)
shows how to distinguish them by fold and step.

## Panels, forecasters, and fitted models

| Object | What it describes | Example |
| --- | --- | --- |
| [`Panel`](../reference/api/zukunft.md#zukunft.Panel) | The observations, their frequency, and the role of each column | Monthly passenger counts through a cutoff |
| [`Forecaster`](../reference/api/zukunft.md#zukunft.Forecaster) | Which models to fit and how to prepare the data | A seasonal baseline and Holt-Winters |
| [`Fitted`](../reference/api/zukunft.md#zukunft.Fitted) | What the models learned from the available history | A fit you can reuse to forecast three or twelve months |
| [Forecast frame](../reference/schemas.md#forecasts) | A prediction for each series, model, and future timestamp | The passenger count for July 1960 |

`forecast` fits the models and returns predictions in one call. Separate
`fit` and `predict` calls let you inspect the fit, request a shorter horizon,
or [save the model](../how-to/persistence.ipynb) for later use.

## Local and shared models

A local model estimates parameters separately for each series. An airline's
forecast depends on that airline's history. A shared model can learn patterns
across several series. For example, a regression can learn how weekly sales
vary with price across products in the same warehouse.

A shared model still needs a rule for predicting multiple steps. A direct
model can fit one estimator for each step. A recursive model predicts one
step at a time and uses each prediction as an input to the next step.
The [LightGBM tutorial](../tutorials/tabular.ipynb) compares both strategies
on the same hourly observations.

### Reuse features across forecast steps

For a 48-hour direct forecast, lag 48 always reads the value 48 hours
before the target time. `Direct` can compute that lag and its trailing
average once for all 48 estimators. The [availability rules](availability.md)
can make several shorter lags read the same value, so one shift supplies
them all. Lag 1 changes with the forecast step. Put the two
averages in separate `zk.window` calls so the changing lag doesn't force
both averages to run again. When you predict on the original panel and
horizon, the model can reuse the future feature rows it kept during fitting.

Use native Polars expressions for row-wise calculations. Name a statistic
once and refer to it with `pl.col`. This example computes the trailing
average from up to 24 available values in each series and reuses it to
measure the latest observation's deviation.

```python
import polars as pl
import zukunft as zk

recent = zk.lag("y", 1)
features = [
    recent,
    zk.window(recent.mean().alias("day_mean"), n=24),
    (recent - pl.col("day_mean")).alias("deviation"),
    zk.window(zk.lag("y", 48).mean().alias("prior_day_mean"), n=24),
]
```

On a complete recursive grid, a prediction at step `s` supplies lag `k`
at step `s + k`. A fixed `zk.window` tells the model how many earlier rows
it needs. Chained windows need the sum of their trailing offsets. For a
Polars expression such as `recent.rolling_mean(24)`, you can set `lookback`
explicitly. Training checks that the last feature row matches the one
computed from the full history. Check later steps in a backtest as well.

## What changes at each cutoff

zukunft applies the [availability rules](availability.md) before it repairs
history or fits a model. Each fold estimates its own transformations and
calculates its own features. A forecast returns to the target's original
units before zukunft combines models and applies adjustments.

For example, a model can learn on the logarithm of passenger counts. Its
predictions still use thousands of passengers. The score compares those
predictions with the original observations, even if you filled gaps in
the training data.

Rolling target scaling uses the same divisor for a training row and its
lags. The divisor changes with each direct forecast block, so even long
lags need recalculation. For forecasts strictly after a fixed cutoff,
zukunft reverses the scaling with the stored divisor. For seasonal
differences, it starts each phase from the last observed cycle and
accumulates predicted changes separately for each series and sample.
