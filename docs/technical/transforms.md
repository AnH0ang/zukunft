# History preparation and reversible transforms

Two models can share the same repaired history while they train in
different units. For example, both can train on imputed sales, but only
one takes logarithms. Forecasts from both models return to sales units
before the forecaster combines them.

| Stage | Owner | Data it changes | What happens at prediction |
| --- | --- | --- | --- |
| Preprocessing | Forecaster | The visible history shared by all models | A new panel repeats the same preparation |
| Transform | Individual model | The target or selected model inputs | The model reuses its fitted state and reverses target transforms |
| Adjustment | Forecaster | Combined and individual forecasts | The forecaster applies each rule in order |

## What preprocessing can change

After the [cutoff mask](forecaster.md) takes effect, `preprocess` checks
whether the stage list contains `fill_gaps`. If present, it builds the
historical grid first. New rows receive their keys, timestamp, and the
first non-null static labels in time order. Other values start as nulls.

The engine separates the history through the cutoff from later rows.
It applies the remaining stages to history in declaration order. It
then appends the future rows, sorts by keys and time, and validates
the resulting panel.

| Operation | Effect on training rows |
| --- | --- |
| `impute` | Fills selected columns in time order within each series. The default column is the target. Linear and nearest interpolation need surrounding data. Forward and backward fills use one side. Mean, median, zero, and constant fills use the named rule. |
| `with_columns` | Runs your Polars expressions within each series. A later stage can read the columns produced by an earlier stage. |
| `censor(when=...)` | Marks rows where the condition is true. Null conditions count as false. |
| `mask(start, end)` | Marks every timestamp in the closed interval. Multiple masks and censor conditions combine with logical OR. |
| `outliers` | Detects unusual targets on the history available at this stage. It clips them to the bounds, replaces them with the detector prediction, or sets them to null. |

A mark leaves the value in the history. The training code uses the mark
to decide which targets it can learn from. Local training filters marked
rows. Tabular training drops their labels but can still read earlier
values through lag expressions. Built-in transform fits treat marked
targets as nulls. Shared `mask` and `censor` conditions also suppress
the corresponding backtest actuals.

For `outliers`, both `method="null"` and `method="mask"` set the
detected target to null. This operation does not set the row flag
used by `censor`. A later imputation stage can fill the null.

## Detectors and bounds

`zk.outliers.detect` returns the original value, the detector prediction,
the lower and upper bounds, a score, and `is_outlier`. A value exactly on
a bound is inside the interval. A missing comparison gives a false flag.

| Detector | Prediction | Spread |
| --- | --- | --- |
| `hampel` | Local median | 1.4826 times the local median absolute deviation |
| `zscore` | Local mean | Local population standard deviation |
| `stl` | Seasonal component plus the centered rolling median of the deseasonalized series over `2 × season + 1` rows | 1.4826 times the median absolute residual for that series |
| `model` | One-step forecast from a single-model expanding backtest | Half the distance between the two forecast quantiles |

The first three detectors set the bounds at the prediction plus and
minus `sigmas` times the spread. The model detector uses the supplied
quantiles as its bounds. For a shortest series of length `m`, it fits
`m - 2` folds and requires at least three observations per series.
The score is the absolute error divided by the spread, with zero for
an exact match. Centered windows can use neighboring observations on
both sides of a historical point. A rolling backtest runs detection
again using the history of that fold.

## Transform state belongs to a model

For each stage, `fit_transforms` fits parameters on the output of the
preceding stage. It collects the parameter frame, applies the transform,
and checks the resulting inputs for non-finite values. A stage name
identifies its state under `fit.state["model.stage"]`. Repeated operations
in one model need different names.

The example fills a missing timestamp and learns a scale on the repaired
history. The last target is 18. The naive forecast returns 18 in the
original units.

```python
import polars as pl
import zukunft as zk

p = zk.Panel(
    pl.DataFrame({"id": ["A"] * 3, "t": [1, 3, 4], "y": [10, 14, 18]}),
    keys="id",
    time="t",
    target="y",
    freq="1i",
    cutoff=4,
)
fc = zk.Forecaster(
    {"last": zk.models.Naive(transforms=[zk.transforms.scale(by="id")])},
    preprocessing=[zk.preprocessing.fill_gaps(), zk.preprocessing.impute("linear")],
)
assert p.validate()["gaps"][0] == 1
fit = fc.fit(p, h=2)
assert fit.state["last.scale"]["center"][0] == 13.5
assert fit.predict()["pred"].to_list() == [18.0, 18.0]
```

`scale`, `boxcox`, and `custom` pool the training rows by default.
Use `by` with keys or static columns to estimate a separate set of
parameters per group. Operations that need time order, including
differences and rolling scales, work per series. The `on` selector
chooses columns. Keys and time cannot be transformed. Scaling selects
numeric columns only.

## Scaling and changes of units

For a fixed scale, the engine subtracts a center and divides by a divisor.
A zero or missing divisor becomes one. The state records
`zero_variance` and the report identifies the affected fit.

| `scale` method | Center | Divisor |
| --- | --- | --- |
| `standard` | Mean | Population standard deviation |
| `minmax` | Minimum | Maximum minus minimum |
| `robust` | Median | 75th percentile minus 25th percentile, with linear interpolation |
| `robust_mad` | Median | Median absolute deviation about the median |
| `mean_abs` | Zero | Mean absolute value |

`scale("mean_abs", window=n)` stores the last window's divisor per
series. For a training row at step `s`, the rolling mean uses at most
`n` values ending `s` steps before that row. The tabular feature plan
uses the same divisor for the row and its target lags. In-sample
inversion uses the corresponding one-step divisor. Future inversion
uses the stored divisor. For a fixed cutoff and predictions strictly
after it, the engine can skip calculating historical divisors entirely.

`log1p` maps `y` to `log(1 + y)`. With `bias="smearing"`, the engine
estimates a correction from the model's one-step predictions. It takes
the mean finite ratio `(actual + 1) / (pred + 1)` and defaults to one
if no ratio is available. The inverse point forecast is
`exp(z) × correction - 1`. Quantile inversion uses `exp(z) - 1`.

`boxcox` requires positive input. For power `λ` it computes
`(y^λ - 1) / λ` and inverts with `(1 + λz)^(1/λ)`. A power with absolute
value below `1e-10` uses the natural logarithm and exponential. You can
supply `lmbda` or let the numerical kernel estimate it on non-null values.

## Time-dependent inverses

`detrend` uses the step relative to the training cutoff as the regressor.
It stores the origin, slope, and intercept of the fitted line. The slope
falls back to zero when undefined. At prediction, the inverse adds the
line evaluated at each requested timestamp.

`deseasonalize` indexes each observation by its phase relative to the
cutoff. In additive mode, the phase effect is the mean deviation from
the series mean. In multiplicative mode, it is the mean ratio to the
series mean. The inverse adds or multiplies by the effect at the
forecast phase.

`diff(k)` computes `y[t] - y[t-k]`. `auto_diff` chooses a differencing
order per series up to `max_diffs`. For a period of two, the first two
future differences have different anchors. If the last levels were
10 and 20, future differences of 1, 2, 3, and 4 reconstruct the following
levels.

| Forecast step | Anchor or previous restored level | Difference | Restored level |
| --- | ---: | ---: | ---: |
| 1 | 10 | 1 | 11 |
| 2 | 20 | 2 | 22 |
| 3 | 11 | 3 | 14 |
| 4 | 22 | 4 | 26 |

The inverse keeps a single anchor per series and phase from the last
observed cycle. It groups cumulative sums by series and phase. A sample,
scenario, model, or fold identifier keeps its path separate when present.
Higher orders repeat the restoration in reverse order. A skipped step
would leave later levels without a required difference. This is why
the forecaster requires contiguous steps and a method that handles
errors on a full path or on restored levels.

For several transforms, the inverse walks the stages backward. A
difference or rolling scale can need the original history in an
intermediate unit. The engine reapplies the earlier transforms using
their stored parameters to obtain that history.

## Custom transforms

`zk.transforms.custom` accepts state aggregations, a forward expression,
and an inverse expression. Give state columns names that do not collide
with the panel. The forward expression's output name selects the
transformed column.

```python
import polars as pl
import zukunft as zk

stage = zk.transforms.custom(
    state=[pl.col("y").mean().alias("baseline")],
    apply=(pl.col("y") - pl.col("baseline")).alias("y"),
    invert=pl.col("y") + pl.col("baseline"),
    by="id",
    name="center",
)
data = zk.datasets.synthetic(n_series=2, length=20, h=2)
zk.testing.check_transform(stage, data.train)
```

A class implementing `Transform` can supply its own `fit`, `apply`,
and `invert` methods. `check_transform` checks that the original values
survive a round trip and that a small increase survives the inverse.
Use it on representative data, including the edges of the transform's
domain. The [transform guide](../how-to/transform.ipynb) and
[detector examples](../how-to/detectors.ipynb) show further applications.
