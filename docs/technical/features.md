# How a feature reads the panel

A lag is a column reference with a declared distance. The expression
`zk.lag("y", 1)` refers to `y_lag1`. When you call `panel.featurize`,
the engine finds these references in the Polars expressions, builds each
lag column once, and then evaluates the expressions in declaration order.
The distance can change with the forecast step while the column name
stays the same.

## Two time boundaries

First, `panel.as_of(cutoff)` masks observations beyond the actual
forecast origin. Second, the lag distance limits what each training
row could have seen at its own origin. To inspect the same inputs as
a forecast, call `as_of` before `featurize`. A call to `featurize` on an
unmasked panel uses the values in that frame.

Suppose a row has timestamp `t` and predicts `s` steps ahead. Its origin
is `t - s` in grid units. For a requested lag `k` the feature builder
chooses the following distances.

| Input | Effective distance | Latest possible source |
| --- | --- | --- |
| Target | `max(k, s)` | `t - s` |
| Observed input with reporting delay `d` | `max(k, s + d)` | `t - s - d` |
| Known or static input | Read with `pl.col` | The value on the row, subject to the panel's availability mask |

At step three, lag one and lag two of the target read the same value.
Lag seven still reads seven steps back. This rule assumes one row per
grid point. Repair missing timestamps before calculating lags.

```python
import polars as pl
import zukunft as zk

data = pl.DataFrame(
    {
        "id": ["A"] * 8,
        "t": range(1, 9),
        "y": range(10, 90, 10),
        "meter": range(101, 109),
    }
)
panel = zk.Panel(
    data,
    keys="id",
    time="t",
    target="y",
    freq="1i",
    observed="meter",
    delay={"meter": 1},
)
features = [
    zk.lags("y", 1, 2, 7),
    zk.lag("meter", 1),
    zk.lag("y", 1).rolling_mean(2).alias("mean2"),
    (pl.col("y_lag1") - pl.col("mean2")).alias("change"),
]
row = panel.as_of(5).featurize(features, step=3).collect().row(-1, named=True)
assert row["t"] == 8
assert (row["y_lag1"], row["y_lag2"], row["y_lag7"]) == (50, 50, 10)
assert row["meter_lag1"] == 104
assert (row["mean2"], row["change"]) == (45.0, 5.0)
```

The rolling mean uses the clamped lag column. At times 7 and 8 this
column holds 40 and 50. The expression following the mean can refer to
`mean2` by name.

## Expression order and scope

Each expression must produce a single, unique name. The visible inputs
are the keys, time, static and known columns, generated lags, and earlier
feature outputs. Reading an unlagged target, an unlagged observed column,
or a future alias fails during planning. The engine rejects an explicit
`.over()` inside a feature because the scope already determines the
grouping. A later Polars operation such as a negative shift can still
look forward. Choose operations that use only the permitted history.

| Scope | Rows that enter an expression | How the result aligns |
| --- | --- | --- |
| Ordinary expression | Each series ordered by time | One output per row. A scalar reduction broadcasts across the series. |
| `zk.window(expr, n)` | At most the last `n` rows through the current row | Polars rolls over integer row positions within each time-ordered series and maps results back to the input rows. Omitting `n` gives an expanding window. |
| `zk.history(expr)` | The ordered rows through the series cutoff | One reduction per series joins to all its rows, including future rows. |
| `zk.across(expr, by=...)` | Rows at the same timestamp, optionally grouped by keys, static columns, or known inputs | Each matching row receives the group result. |

A history statistic uses all the training history available at the fold
cutoff. It can therefore include observations later than an individual
training row. Choose a window over a lag when the statistic must evolve
at each row. Group several independent reductions in the same scope
to share the aggregation. Put dependent expressions in separate stages.

```python
import polars as pl
import zukunft as zk

p = zk.datasets.synthetic(n_series=3, length=20, h=2, freq="1i").train
lag = zk.lag("y", 1)
plan = p.featurize(
    [
        zk.window(lag.mean().alias("recent"), n=4),
        zk.history(lag.mean().alias("typical")),
        zk.across(lag.mean().alias("market")),
    ]
)
values = plan.collect()
assert values.group_by("id").agg(pl.col("typical").n_unique())["typical"].max() == 1
assert values.group_by("time").agg(pl.col("market").n_unique())["market"].max() == 1
```

## Ordered and unordered inputs

The feature builder can shift a time-ordered column directly. It
compares every key with its shifted value to prevent a lag from crossing
a series boundary. For unordered input, one plan groups each series into
ordered lists, shifts the lists, and explodes them together. Another
uses a time-ordered Polars window. The choice depends on the input
ordering, frame size, and use of rolling scales.

The [tabular estimator](learning.md) determines the step passed to
the feature builder.

- `Direct` uses the last step of each block to clamp the lags shared by
  that block. With `block=3` and `h=5`, the two clamps are 3 and 5.
  Explicit `steps` use their own distances.
- `Recursive` trains on one-step inputs. At prediction it inserts each
  forecast before calculating the next step. Observed lags require
  `observed="hold"`. Their clamp advances with the step and reporting delay.
- `MultiOutput` uses one feature row with several shifted target columns.
  Rows without the full target sequence drop out of training.

## Writing efficient feature plans

Use native Polars expressions for arithmetic, calendar fields and rolling
statistics. Give a reused calculation an alias and reference it with
`pl.col`. The engine evaluates row-wise arithmetic without grouping.
For example, the following features use one rolling mean for both the
level and the deviation.

```python
import polars as pl
import zukunft as zk

lag = zk.lag("y", 1)
features = [
    lag,
    lag.rolling_mean(7, min_samples=1).alias("week"),
    (lag - pl.col("week")).alias("deviation"),
]
```

Choose `min_samples` explicitly when you need partial windows. For a
reduction without a dedicated rolling method, use `zk.window`. Group
independent reductions with the same window length in one call.

On a contiguous recursive grid, a prediction at step `s` supplies the
lag-`k` input at step `s + k`. If only row-wise operations depend on lags,
the engine gathers just the forecast rows, including held observations.
Without a lookback limit it can also compute fixed calendar inputs once.
Rolling features that depend on predictions still need earlier rows.
History scopes, rolling target scales and moving windows over held
observations use the general feature plan.

If you set `lookback`, training compares the
last feature row computed with that tail to the full-history result.
A difference raises an error. This check covers the last training row.
Longer seasonal dependencies may still matter at later steps.

## Calendars and time-series calculators

`zk.fourier(time, season, order)` uses the dense rank of time within
each series. Rank one has phase zero. For harmonic `j`, the angle is
`2π × j × (rank - 1) / season`. A different history start can shift the
phase. Each harmonic produces a sine and a cosine column.

`zk.holidays(time, country, distance=True)` casts time to dates and
looks up a cached calendar for 1900 through 2200. The optional distances
count calendar days to the next holiday and since the previous one.
Both distances equal zero on a holiday. This helper needs the
`holidays` extra.

The [time-series calculators](../reference/api/ts.md) return Polars
expressions. Use them on a grouped frame or place a lagged input inside
`history` or `window`. The `minimal` preset supplies ten summaries.
`efficient` omits the quadratic entropy calculations. `comprehensive`
adds sample entropy and five approximate entropy settings.

`zk.ts.relevant` marks candidate history reductions for selection.
The tabular engine tests them on each training matrix after it splits
the rows into estimator groups. The test depends on the distinct
non-null values of the feature and target.

| Data | Test |
| --- | --- |
| Either column is constant | Set the probability to one |
| Both columns are binary | Fisher's exact test |
| Only the feature is binary | Two-sample Kolmogorov-Smirnov test on target values |
| Only the target is binary | Mann-Whitney U test on feature values |
| Neither column is binary | Kendall's rank correlation test |

For each requested false discovery rate, the engine applies the
Benjamini-Yekutieli correction. Columns above the threshold leave the
estimator input before encoding. The lazy feature view still contains
all the candidates. A new backtest fit repeats selection on its training
rows. See the [feature recipes](../how-to/features.ipynb) and
[calculator examples](../how-to/calculators.ipynb).
