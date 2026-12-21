# Backtests, calibration, and model selection

A backtest advances the forecast origin through the panel. Every
validation row records the cutoff used to produce the prediction and
the step that separates the two timestamps. A forecaster can use the
same mechanism inside `fit` to estimate weights, multipliers, or
prediction intervals.

## Constructing the folds

Let `T` be the end of the validation period, `h` the number of scored
steps, `g` the gap, and `s` the stride. The final cutoff is
`T - h - g`. Each preceding cutoff moves back by `s` grid steps. The
default stride is `h`. `Split.cutoffs(panel)` returns the cutoffs in
chronological order with zero-based fold numbers.

A fixed panel cutoff defines `T`. For `None`, `"latest"`, or `"series"`,
the split uses the latest non-null target time in the panel. The
standard schedule applies the same cutoff to every series.

```python
import polars as pl
import zukunft as zk

data = zk.datasets.synthetic(n_series=2, length=20, h=3, freq="1i")
cv = zk.splits.sliding(h=3, folds=3, stride=2, gap=1, history=8)
assert cv.cutoffs(data.panel)["cutoff"].to_list() == [11, 13, 15]

fc = zk.Forecaster({"last": zk.models.Naive()})
bt = zk.backtest(fc, data.panel, cv)
assert bt["step"].unique().sort().to_list() == [2, 3, 4]
assert bt.height == 2 * 3 * 3
scores = zk.evaluate(bt, zk.metrics.mae(), by=["model", "fold"])
assert scores.height == 3
assert bt.filter(pl.col("time") == 15)["fold"].n_unique() == 2
```

| Fold | Eight training times | Unscored gap | Scored times |
| ---: | --- | ---: | --- |
| 0 | 4 through 11 | 12 | 13, 14, 15 |
| 1 | 6 through 13 | 14 | 15, 16, 17 |
| 2 | 8 through 15 | 16 | 17, 18, 19 |

Time 15 has two forecasts per series. One was issued at time 11 for
step 4. The other was issued at time 13 for step 2. Grouping by time
alone loses this information. For a strict comparison at the same
lead, group by `step` as well as `model`.

`expanding` retains every available training row through the cutoff.
`sliding` retains rows later than `cutoff - history` through the cutoff.
`holdout` creates one fold. An integer `cv` requests that many expanding
folds and requires `h=` in `backtest`.

You can supply a frame with `fold` and `cutoff` plus `h=`. With no
series keys it must contain one cutoff per fold. Including all series
keys requests per-series cutoffs and requires local models. The engine
joins those keys, masks later targets, and uses each series' last
remaining target as its effective origin.

## Work inside a fold

1. Build the training panel with the fold's cutoff and any history
   restriction. The horizon for fitting and prediction is `h + gap`.
2. Fit the procedure when due. For a reused fit, pass the fold's training
   panel to `predict(data=...)`.
3. Drop the gap rows without renumbering the remaining steps.
4. If `insample=True`, append the fitted object's one-step predictions.
   With a reused fit these belong to the last training run.
5. Join `actual` from the original panel on keys and timestamp. Shared
   `mask` and `censor` conditions set excluded actuals to null. Attach
   the fold number.
6. Call `log(fold)` if supplied. Then collect the fold or send it to the
   [Parquet sink](lifecycle.md).

`refit=True` trains at every fold. `False` trains only on the first
fold. A positive integer `k` trains on the first fold and every `k`th
fold after that. The counter follows the order of the folds, even
when a custom schedule has nonconsecutive fold numbers. Reusing the fit
also reuses transform parameters, calibrated errors, and learned
combination weights.

On a complete, eager unit grid, expanding backtests can validate
continuity once. The engine checks for missing targets, duplicate
timestamps, and noncontiguous rows. It retains only each series'
start time for the shortcut. Each fold computes its own length.
The shortcut excludes sliding histories, shared preprocessing, static
columns, and irregular inputs.

## How evaluation groups observations

`zk.with_actual` makes a left join on keys and time. Missing outcomes
remain null. `zk.evaluate` filters rows with null actuals or predictions
before aggregation. It accepts a metric, an aliased Polars expression,
or a sequence. Passing a lazy result keeps the calculation lazy.

| Request | Data used |
| --- | --- |
| Default `by="model"` | All eligible forecast rows for each model, including repeated times in overlapping folds |
| `by=None` | One aggregate across all eligible rows |
| Static grouping column | First non-null historical label per series, obtained from `panel=` when absent from the forecast |
| MASE or RMSSE | Historical seasonal differences per series through each forecast cutoff |
| Relative skill | Baseline predictions joined on the remaining forecast identity after removing `model` |
| Metric with inferred quantiles | Numeric levels parsed from the forecast's quantile columns |

Each metric supplies its formula. Its name controls the output column.
For example, you can score two seasonal lags together using
`[zk.metrics.rmsse(7).replace(name="weekly"), zk.metrics.rmsse(28).replace(name="four_weeks")]`.
The evaluator joins the required history and groups all built-in scores
in one aggregation.

For MASE, the denominator is the mean absolute seasonal difference.
For RMSSE it is the mean squared seasonal difference. The engine
normalizes squared errors before averaging and taking the square root.
A zero denominator becomes null. The supplied `panel` controls the
available scale history. For a sliding backtest on the full panel, the
scale includes earlier observations through the cutoff even when the
estimator retained a shorter window.

`zk.select` sorts finite scores by the metric's direction and breaks
ties by model name. `zk.weights(method="best")` gives each winner
weight one. For `"inverse_error"`, weights are proportional to reciprocal
error and sum to one within the group. If several models have zero
error, they split all the weight equally. The inverse rule requires a
lower-is-better metric.

`zk.combine` joins on every weight column except `weight` and sums each
weighted prediction and quantile. Include the grouping columns in the
prediction frame before using externally computed group weights.
`zk.override` appends matching external point forecasts under another
model name. The new rows have null quantile columns. The
[scoring examples](../how-to/scores.ipynb) and
[metric reference](../reference/api/metrics.md) cover the available
metrics.

## Which fits learn from other fits

Each learned stage runs validation on the supplied training panel.
If the procedure itself runs inside an outer backtest, the outer
training cutoff limits the inner data. An integer inner `cv` uses
expanding folds with the current fit horizon.

| Stage | What the inner fit includes | What the outer fit retains |
| --- | --- | --- |
| Learned `Ensemble` | Only the named members and their dependencies, with point predictions and no final adjustments | Grouped `best` or `inverse_error` weights |
| `Stack` | The same dependency selection | A copy of the meta-estimator fitted to a matrix of complete out-of-fold member predictions and their actuals |
| `multiplier` | All models, with point prediction and no final adjustments | The ratio of summed actuals to summed predictions by model and group. A zero denominator gives a factor of one. |
| `conformal` | All models and adjustments with point prediction | Adjusted validation errors, scales, and normalized scores |

This order matters for a multiplier and calibration in the same fit.
Each conformal fold learns its own multiplier on earlier rows. The
calibration errors therefore measure what remains after multiplication.
Use `zk.explain` to inspect the [nested plan](forecaster.md).

## Conformal offsets

For each series, the calibration code takes the mean absolute target
over the prepared training history through the fit cutoff. A zero or
missing scale becomes one. For each usable validation row it saves
`error = actual - pred` and `score = error / scale` under
`fit.state["conformal"]`. These errors are in original target units
before division. A single fitted scale per series normalizes the
validation rows across folds.

A pool always includes `model` and `step`. The `by` columns split that
pool further. For requested probability `q`, each existing pool needs at
least `ceil(1 / min(q, 1 - q))` observations. A request for several
levels uses the largest requirement. The counts come from the original
errors before any reflection.

```python
import zukunft as zk

data = zk.datasets.synthetic(n_series=5, length=48, h=2, freq="1i")
fc = zk.Forecaster(
    {"last": zk.models.Naive()},
    uncertainty=zk.uncertainty.conformal(cv=4),
)
fit = fc.fit(data.train, h=2)
scores = fit.state["conformal"]
assert scores.group_by("model", "step").len()["len"].to_list() == [20, 20]
pred = fit.predict(quantiles=zk.interval(0.9))
assert pred["q0.05"].le(pred["q0.95"]).all()
```

Five complete series and four folds give 20 errors per step. That
meets the requirement for a 90% interval. Adding `by="id"` here would
leave only four errors per step in each pool.

- `method="distribution"` combines the signed scores and their negatives.
  The offset is the linearly interpolated quantile at probability `q`.
- `method="error"` takes the `abs(2 * q - 1)` quantile of absolute scores.
  It subtracts this radius below the median, adds it above the median,
  and uses a zero offset at the median.

At prediction time the engine recomputes the target series' scale from
the supplied history. It multiplies the normalized offset by this scale
and adds it to the adjusted point. If a new group has no scores,
`transfer=True` allows the broader model and step pool. Transfer cannot
increase the sample size of an existing group. A step absent from the
whole calibration schedule has no pooled estimate.

### Conformal paths

`sample` pivots the validation scores into a matrix with one column per
requested step. Each complete row describes a historical error path.
The joint method uses a pool per series and model. It shares a random
row position across pools ordered by fold. Aligned complete folds
therefore select the same validation episode. Different missing folds
can break that correspondence.

The independent method samples separately from the specified groups.
The distribution method also chooses a sign for the whole path. Each
draw adds the chosen sequence times the receiving series' scale to the
adjusted point vector. This preserves within-path dependence that
separate marginal quantiles cannot express.

## Tuning and routing

`zk.objective` builds a forecaster for an Optuna trial and evaluates
each fold with `by=None`. It saves the fold scores in the trial's user
attributes. The objective returns the arithmetic mean across folds for
each requested metric. This gives each fold equal weight even when
their row counts differ. Single-objective studies report the running
mean for pruning. For several objectives, the study uses each metric's
direction.

`zk.tune` creates a seeded TPE sampler by default. You can supply an
existing study, storage, sampler, or pruner. Its result exposes the trial
table, a rebuilt best specification for a single objective, and Pareto
specifications for multiple objectives. `zk.Tuned.fit` runs the search
on the current training panel and fits the winning procedure on that
panel. A new outer fit repeats the search.

### Trial results and callbacks

The `tune` extra installs Optuna. Use `objective.direction` for one
metric or `objective.directions` for a sequence. Their values are
`"minimize"` or `"maximize"`, in the order you supplied the metrics.
For a custom study, pass these directions to `optuna.create_study`
and call `study.optimize(objective, ...)`. The `study=` argument to
`zk.tune` also accepts an existing study.

| Result field | Contents |
| --- | --- |
| `result.study` | The Optuna study with its trial history and storage configuration. |
| `result.trials` | A Polars frame with `trial`, `parameters`, `folds`, `scores`, `state` and `seconds`. Each entry in `folds` holds one score per metric. |
| `result.best` | The winning forecaster rebuilt with a fixed trial for a single objective. Call `fit` on it to train on the full history. |
| `result.pareto` | Rebuilt forecasters for trials on the Pareto front. With several objectives, choose among them using the trade-off relevant to your application. |

This example evaluates absolute and squared errors. The search callback
receives the study and finished trial. In a backtest the callback receives
the complete forecast frame for one fold, including actuals.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
cv = zk.splits.expanding(h=3, folds=2)
metrics = [zk.metrics.mae(), zk.metrics.mse()]


def build(trial):
    width = trial.suggest_int("width", 2, 8)
    return zk.Forecaster({"level": zk.models.WindowAverage(window=width)})


def record_trial(study, trial):
    completed.append((study.study_name, trial.number))


completed = []
objective = zk.objective(build, data.train, cv, metric=metrics)
assert objective.directions == ["minimize", "minimize"]
result = zk.tune(build, data.train, cv, metric=metrics, n_trials=3, log=record_trial)
assert len(completed) == result.trials.height == 3
assert len(result.pareto) == len(result.study.best_trials)

folds = []
zk.backtest(result.pareto[0], data.train, cv, log=folds.append)
assert len(folds) == 2 and "actual" in folds[0].columns
```

The final backtest demonstrates the callback on a candidate chosen using
those folds. Use an outer split with `zk.Tuned` for a single objective,
or a separate holdout after choosing a Pareto candidate, to measure
performance on unseen observations.

### Fit and reuse routes

`zk.Routed.fit` evaluates rules in order against `panel.as_of(None).profile()`.
The profile includes length, zero share, the mean demand interval, and
the squared coefficient of variation for nonzero targets. The first
matching rule claims a series. A null predicate leaves it available
for later rules. Remaining series use the default. Each nonempty route
trains a separate procedure. Reused fits retain those key assignments.
The resulting object supports `predict`, `sample`, `report` and
`insample`. For one-off forecasts, both
[`Routed.forecast`](../reference/api/zukunft.md#zukunft.Routed.forecast)
and [`Tuned.forecast`](../reference/api/zukunft.md#zukunft.Tuned.forecast)
fit the procedure, then pass the prediction options to the result.

See the [backtest tutorial](../tutorials/backtesting.ipynb),
[Optuna examples](../how-to/tuning.ipynb), and
[routing examples](../how-to/routing.ipynb).
