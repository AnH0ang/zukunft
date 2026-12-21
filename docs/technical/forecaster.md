# What happens during fit

`fc.fit(panel, h, quantiles)` resolves the model inputs, prepares the
history, and trains each model in dependency order. A fit retains both
the supplied panel and the prepared history. This distinction matters
when a stage imputes a target or removes an observation from training.
A later comparison with the input can still use the original target.

## The schema comes first

`Panel` converts its input to a Polars `LazyFrame` and reads the schema.
It expands selectors for keys and covariates at that point. Each role
must refer to an existing column. A column can have only one role.
Keys must contain at least one column. The target and optional weight
must be numeric or have the Polars `Null` type.

Names such as `model`, `cutoff`, `step`, `pred`, `actual`, `fold`, `sample`,
`scenario`, and `level` belong to the result schema. The constructor also
reserves generated lag suffixes such as `_lag7` and quantile names such
as `q0.1`. A hierarchy adds its own `level` column.

| Time column | Valid grid | Example of a length in steps |
| --- | --- | --- |
| Integer | A positive integer interval such as `"2i"` | `h=3` advances six index units |
| `Date` | Days, weeks, months, quarters, or years | `h="2w"` on `"1d"` gives 14 steps |
| `Datetime` | Calendar periods or intervals down to nanoseconds | `h="1h"` on `"15m"` gives four steps |

A length written as an integer already counts steps. A duration string
must divide into whole steps within the same unit family. For example,
`"1q"` spans three `"1mo"` steps. A calendar month has no fixed count of
days, so `"1mo"` fails on a daily grid.

## The specification sets execution order

The `Forecaster` constructor visits each named model's dependencies before
the model itself. It rejects missing members and cycles. You can list an
ensemble before its members in the input mapping. The resulting read-only
mapping places the members first. Use `replace` to make a variation.

Each model or stage owns its settings and the operations specific to it.
For example, `Ensemble` defines how to learn weights and combine forecasts.
The forecaster schedules the backtest, supplies the member forecasts, and
stores the learned weights on the fit. You can reuse the same model across
folds because each fit keeps its own state.

The constructor also checks that transform names are unique within each
model. Differencing requires contiguous steps and either conformal or
bootstrap uncertainty. Direct quantile regression needs a supported
`Direct` estimator. Bootstrap uncertainty accepts local models and
`Recursive`. A reconciliation adjustment must come last.

## Binding and planning

Three inspection calls answer different questions before training.

| Call | What the result means |
| --- | --- |
| `fc.inputs(panel)` | One row per model and input. Named combinations list their member names with role `model`. On an aggregated panel, `bottom_only` identifies inputs without an aggregation rule. |
| `fc.training_frame(panel, model, step)` | A lazy view of the masked, preprocessed, transformed history. A tabular model builds a feature matrix for the requested step. The view precedes estimator encoding and fitting. |
| `zk.explain(fc, panel, h, cv)` | One row per planned model fit, with the outer `fold`, an optional `inner_fold`, and the responsible `stage`. |

`explain` checks the bindings, plans transforms, resolves calendar model
settings, and validates direct step schedules. It expands the validation
work for learned combinations, multipliers, conformal calibration, and
tuning. Each model row represents one call in the procedure. A local
model can fit thousands of series in that call. A direct model can train
several estimators.

```python
import zukunft as zk

data = zk.datasets.synthetic(n_series=4, length=40, h=2, freq="1i")
fc = zk.Forecaster(
    {
        "blend": zk.models.Ensemble("last", "mean"),
        "last": zk.models.Naive(),
        "mean": zk.models.HistoricAverage(),
    },
    uncertainty=zk.uncertainty.conformal(cv=3),
)
assert list(fc.models) == ["last", "mean", "blend"]
plan = zk.explain(fc, data.train, h=2)
assert plan["stage"].to_list().count("fit") == 3
assert plan["stage"].to_list().count("conformal") == 9
```

The outer plan has three rows. Each inner fold repeats those three rows.
A mean blend has no additional parameters. A learned blend adds its own
inner validation. A tuning plan uses the first seeded trial as a template.
A routing plan lists every branch. The actual work changes if a trial
stops early or a branch has no matching series.

During `fit`, the forecaster sorts quantiles and rounds each to four
decimals. Levels must remain distinct and strictly inside the unit
interval. Binding checks native quantile support, the requested
hierarchy, and the grouping columns for uncertainty, adjustments, and
ensembles. Those groups can use keys, static columns, and `step`.
The horizon must span at least one panel step.

## The cutoff determines visibility

`prepare` in `forecaster/origin.py` resolves the forecast origin before it runs any preprocessing.

| `cutoff` | Origin used by the fit |
| --- | --- |
| `None` | The last non-null target time must agree across all series. Every series needs a target. |
| `"series"` | Each series uses its own last non-null target time. |
| `"latest"` | The maximum target time across series applies to all of them. Earlier-ending series may have trailing gaps. |
| A timestamp or integer | Each series uses the specified origin, cast to the panel's time dtype. |

Setting `cutoff` declares the origin. `as_of` applies the availability
rules and sorts the public frame by keys and time. Rows after the cutoff
remain in the frame because they can contain known inputs. If the origin
is `c`, the following limits apply in panel steps.

| Role | Last readable step relative to `c` |
| --- | --- |
| Target and weight | 0 |
| Observed covariate with delay `d` | `-d`. The default delay is zero. |
| Known covariate with lead `l` | `l`. Without a declared lead, the supplied values remain visible. |
| Keys, time, and static columns | No time limit |

```python
import polars as pl
import zukunft as zk

rows = pl.DataFrame(
    {
        "id": [1] * 5,
        "t": [1, 2, 3, 4, 5],
        "y": [2, 3, 5, 7, 11],
        "plan": [10, 11, 12, 13, 14],
        "count": [20, 21, 22, 23, 24],
    }
)
p = zk.Panel(
    rows,
    keys="id",
    time="t",
    target="y",
    freq="1i",
    known="plan",
    lead={"plan": 1},
    observed="count",
    delay={"count": 1},
)
visible = p.as_of(3).frame.collect()
assert visible["y"].to_list() == [2, 3, 5, None, None]
assert visible["plan"].to_list() == [10, 11, 12, 13, None]
assert visible["count"].to_list() == [20, 21, None, None, None]
```

An earlier `as_of` can hide more data. A later one cannot recover values
that an earlier mask removed. Keep the original panel if you need to move
the cutoff forward. The same rule applies to evaluation, where the original
panel supplies the outcomes.

## Validation examines the prepared rows

If the shared stages contain `fill_gaps`, the engine adds missing history
rows before the other [preprocessing stages](transforms.md). It then
runs `validate`. You can also call `panel.validate()` yourself to inspect
the source before repair.

| Diagnostic | How to interpret it |
| --- | --- |
| `duplicates` | Historical row count minus the number of distinct timestamps |
| `gaps` | Expected timestamps between the series start and cutoff that have no row |
| `off_grid` | Distinct timestamps outside the grid anchored at the series start |
| `varying_static` | At least one static column has multiple non-null values in the history |
| `null_time` | The history contains a row with no timestamp |
| `length`, `last_target` | Number of non-null targets on dated rows and the latest target time |
| `short`, `lagging` | Fewer than two targets, or a final target earlier than the panel maximum or missing |

The first five checks can stop a fit. The last two rows contain
diagnostics and inputs to later decisions. A row with a null target
occupies a grid slot. Imputation repairs that value. Adding missing
timestamps alone cannot fill it.

For fixed integer and daily or weekly date grids, validation counts
occupied slots. For other grids, it compares generated timestamps with
the observed set in both directions. A duplicate cannot hide a gap.
On an ordered unit grid, a constant difference between timestamp and
row number proves that each series occupies contiguous slots. If this
check is inconclusive, the full validation runs.

## Training and substitution

For each model, the engine compares the prepared `length` with
`min_history`. This count precedes model-specific exclusions such as
unavailable lag rows. The engine can still reject a short feature matrix.

1. For keys below the threshold, the forecaster trains `fallback` if set.
   Otherwise it records `skipped` and omits those forecasts.
2. For the other keys, `FittedModel.train` binds frequency-dependent settings,
   fits [model transforms](transforms.md), and calls the model.
3. If the grouped fit fails and a fallback exists, the forecaster retries
   the primary model one series at a time. Only failed retries use the
   substitute. Without a fallback, the original error propagates.
4. The engine records state and a report. A fallback keeps the requested
   model name in the forecast. `fit.report()` shows `status`, `reason`,
   and `used` so you can identify the estimator that ran.
5. Learned combinations train after their members. The procedure then
   estimates any multiplier and finally the conformal scores.

An error in binding or panel validation occurs before these retries.
For a global estimator, retrying individual series changes the training
population. Review the report before treating the result as a pooled fit.

The [validation procedure](validation.md) explains the nested fits.
[Execution and storage](lifecycle.md) explains how the engine partitions
series and retains trained parameters.
