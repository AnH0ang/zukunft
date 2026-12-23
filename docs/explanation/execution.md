# Panels, forecasts, and backtests

A panel describes the observations you have. A forecaster describes
what to do with them. Keeping the two separate lets you apply the same
models to several datasets or compare models on the same history.

## The panel defines the series

In the [airline tutorial](../getting-started/first-forecast.ipynb), each
row represents a month. The `id` column identifies the series, `time`
gives the date, and `y` holds the passenger count. The monthly frequency
sets the distance between forecast steps.

A retail panel can use two keys, such as `store` and `product`.
Each pair has its own history. A local model such as Holt-Winters fits
each history separately. A global model can learn patterns across pairs.

The panel holds a lazy Polars query. A column name or type is enough
to check some settings. To find duplicate dates or gaps,
[`Panel.validate`](../reference/api/zukunft.md#zukunft.Panel.validate)
reads the observations.

## The forecaster defines the work

Each model has a name. That name appears in the result, so you can
compare different settings for the same model. Choose a method based
on what you need to keep.

| Call | Result | When to use it |
| --- | --- | --- |
| `fc.forecast(train, h=12)` | A forecast for the next 12 steps | You need predictions once. |
| `fc.fit(train, h=12)` | A fitted object | You need diagnostics, repeated predictions, or a saved model. |
| `fitted.predict(h=3)` | A forecast for the next three steps | You already fitted the model and need a shorter horizon. |
| `zk.backtest(fc, train, cv)` | Predictions and actual values for earlier periods | You want to compare models before using the test data. |

Before fitting, zukunft [hides unavailable values](availability.md) and
applies shared preprocessing. Each model learns its transforms on the
available history. For example, a scaler estimates the center and spread
from the training observations.

zukunft reverses target transforms before it combines forecasts.
If you train on a log scale, the result still uses the original units.
Adjustments can then enforce constraints such as
[totals that add up](../tutorials/hierarchies.ipynb).

## A backtest repeats the forecast at earlier dates

A **fold** consists of a training cutoff and a period to score. For the
airline example, an expanding backtest can use three annual folds.

| Training history | Months to score |
| --- | --- |
| January 1949 through December 1956 | January through December 1957 |
| January 1949 through December 1957 | January through December 1958 |
| January 1949 through December 1958 | January through December 1959 |

By default, the backtest fits the models again at each cutoff. The
evaluation uses the original observations for the dates you score.
This keeps any changes to the training history separate from the outcomes
you use to judge the model.

The 1960 counts stay out of all three folds. After you select a model,
fit it through December 1959 and use 1960 to estimate its error on new data.
The [statistical model comparison](../tutorials/statistical.ipynb) shows
why the winner can change between folds.

## Large panels

[`zk.explain`](../reference/api/zukunft.md#zukunft.explain) lists planned
fits, including validation for ensembles, calibration, or tuning. A single
row can represent many series or several regression estimators.

For operations that process independent series in batches,
`ZUKUNFT_BATCH_SIZE` controls the number of series per batch. The default
is 4,096. A global estimator or a feature that compares stores can still
need data from the entire panel.

Passing a directory to `sink` writes the forecasts to Parquet and returns
a lazy scan. The forecast has finished when the call returns. You can
[filter and score the saved rows](../how-to/persistence.ipynb) without
loading the entire result into memory.
