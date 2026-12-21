# Prediction, intervals, and simulated paths

`fit.predict()` uses the horizon, quantiles, and history from `fit`.
Passing a shorter horizon or a different set of supported quantiles
changes the request. Passing `data=` gives the model another history and
future grid. A prediction leaves the original fit available for reuse.

## A new cutoff with the same model

Pass a complete panel to `data=`, including the history needed by lags,
transforms, and the model. The forecaster prepares that panel again,
checks that its roles and frequency match the fit, and applies the
stored transform parameters. It does not append a supplied fragment
to the old history.

```python
import polars as pl
import zukunft as zk

p = zk.Panel(
    pl.DataFrame({"id": ["A"] * 5, "t": range(5), "y": [2, 4, 7, 9, 15]}),
    keys="id",
    time="t",
    target="y",
    freq="1i",
)
fit = zk.Forecaster({"last": zk.models.Naive()}).fit(p.as_of(2), h=2)
later = fit.predict(data=p.as_of(3))
assert later["t"].to_list() == [4, 5]
assert later["pred"].to_list() == [9.0, 9.0]
assert fit.predict()["pred"].to_list() == [7.0, 7.0]
```

Statistical models receive the saved state and the supplied history
through `update_frame`. A tabular estimator uses its trained encoders
and coefficients with features computed for the new request. A network
uses its trained weights and the supplied context. A custom local
model receives its saved state and the future feature rows. If you need
to learn new parameters, call `fit` again. See the
[model lifecycle](lifecycle.md) for what persists across calls.

A horizon longer than the fitted one fails if any model declares
`requires_h`. This restriction applies to `Direct` and `MultiOutput`.
Conformal calibration also has a fixed horizon. A quantile regression
request must use a subset of the fitted quantiles. Passing `quantiles=[]`
requests only points.

## Grid and input checks

1. The engine constructs timestamps for steps 1 through `h` for each key.
   A common integer cutoff allows a cross join of the known keys and a
   step vector. Other grids use the panel's frequency and cutoff rules.
2. Calendar periods use the original series start as the anchor. A monthly
   series that starts on January 31 can pass through February 28 and
   return to March 31.
3. The engine checks known values by exact keys and timestamp. Missing
   rows and null entries count as missing through the declared lead.
   This check covers declared known columns, including columns excluded
   by an individual model. An omitted hierarchy input only needs values
   at its bottom level.
4. Each model produces rows for the requested grid. The engine can
   attach `cutoff` and `step` by position when the ordered identities
   match. Otherwise, a one-to-one join aligns by keys and time.
   A direct model with selected steps can return a subset.
5. The forecaster combines member rows, applies adjustments, calculates
   remaining quantiles, and sorts the results.

`fit.missing(h)` reports missing cells in the stored panel. To supply
new known values, pass a corrected panel to `predict(data=...)`.
`Panel.extend` adds rows and copies static labels. It cannot infer
a future promotion or price.

## Combinations on the target scale

A named combination uses its members' forecasts after inversion.
The members also retain their own rows. For ordinary quantile forecasts,
the engine applies the same combination separately to each value column.
For simulated paths, it combines the corresponding sample numbers.

| Combination | Computation |
| --- | --- |
| `Ensemble(method="mean")` or `"median"` | Group member values by forecast identity and take the named reduction. |
| `Ensemble(method="trimmed")` | Sort values and remove `floor(trim × member_count)` from each end before averaging. |
| `Ensemble(method="best")` or `"inverse_error"` | Join the [validation weights](validation.md) by member name and optional groups, then sum the weighted values. |
| `Stack` | Pivot members to columns, drop rows with missing member values, and apply a meta-estimator fitted on out-of-fold predictions. |

Three other models create their own nested fits under one output name.

- `Bag` trains copies of its model with separate seeds. An integer
  `seeds` uses consecutive values starting at zero. A sequence supplies
  the seeds explicitly. A tabular estimator must expose `random_state`.
  The output is the arithmetic mean.
- `Residual` fits a base model and joins its one-step residuals to the
  panel as the second model's target. It drops the leading history that
  has no residual. The final prediction adds the two parts.
- `Hurdle` trains a direct classifier on `y > 0` and a direct regressor
  on positive targets. It multiplies the probability by the conditional
  prediction. A constant class gives a fixed probability. With no
  positive targets the regressor returns zero.

## Where intervals enter the calculation

`zk.interval(0.8, 0.95)` yields `[0.025, 0.1, 0.9, 0.975]`.
A quantile column encodes its probability, so `q0.1` means the tenth
percentile. The point estimate `pred` remains a separate column.
It can differ from `q0.5`.

| Method | When the forecaster computes quantiles |
| --- | --- |
| `native()` | The model supplies the requested levels. Inversion restores the target units before combination and adjustments. |
| `quantile_regression()` | The direct estimators fitted for the selected objectives produce their quantiles alongside the point forecast. |
| `conformal()` | The engine adds [calibrated offsets](validation.md) to adjusted point forecasts and reapplies output constraints. |
| `bootstrap()` | The engine generates `n` paths and takes a linearly interpolated empirical quantile across samples for each forecast row. |

`clip` and `round` affect the point and every available quantile.
`multiplier` applies an estimated factor by model and group. The
forecaster runs adjustments in the declared order. After calibration
it reapplies clipping and rounding to keep endpoints in bounds. A
[reconciliation](hierarchies.md) adjustment always comes last. For
reconciled quantiles the engine uses sample paths, including when
the underlying method is native or conformal.

At the end of `predict` the engine sorts the values of the quantile
columns within each row. This prevents crossing at the reported levels.
It does not establish empirical coverage. Use a held-out backtest to
measure coverage and interval width.

## How a path is generated

`fit.sample(n, seed=...)` adds a zero-based `sample` identifier to each
forecast row. The same identifier links all steps in one possible
future. The engine first makes point forecasts. The next operation
depends on where the uncertainty comes from.

| Source | Simulation procedure |
| --- | --- |
| Conformal fit | Select complete, normalized validation error sequences and add them to the adjusted point forecasts. See [conformal paths](validation.md). |
| Statistical model | Compute finite one-step residuals on the model scale. Draw innovations, propagate them through the fitted dynamics, and invert the full path. A constant model repeats its point. |
| Recursive estimator | Sample an error for each step, add it to the prediction, and feed the result into later lags. |
| Direct or multi-output estimator | On the first request, run expanding validation on the fitted horizon and store complete error sequences under `"model.paths"`. Draw a sequence and add it to the point vector. |
| Model with a sampling distribution | Give each draw a seed and call the model's sampling implementation. |

For a direct model with shortest training history of `m` rows and
fitted horizon `h`, the number of validation folds is
`min(4, floor(m / (2 × h)))`. A count below one raises an error.
This calculation leaves at least half the shortest history for
training. A model that supplies neither a simulation method nor usable
residuals needs another source of uncertainty, such as conformal errors.

The default `dependence="joint"` shares random choices across series.
For empirical innovations, the engine restricts residual dates to those
present across the series in each fitted group. A draw indexes the
same date in each aligned series. Lack of common dates raises an error.
For direct paths the engine samples a validation fold. With
`dependence="independent"` each series draws separately.

For statistical innovations, `errors="normal"`, `"t"`, `"laplace"`,
`"skew_normal"`, and `"ged"` fit SciPy distributions to the residuals.
The engine evaluates their inverse cumulative distributions at random
probabilities. Constant residuals give constant draws. For a joint
parametric simulation, series share probabilities. This differs from
matching a historical date. Conformal paths always use validation
errors.

## Quantiles of a total

A two-day demand threshold needs the distribution of two-day totals.
Summing the daily upper endpoints discards the dependence between days.
Keep the sample identifier until after summation.

```python
import polars as pl
import zukunft as zk

data = zk.datasets.synthetic(n_series=3, length=40, h=2, seed=21)
fc = zk.Forecaster({"last": zk.models.Naive()})
fit = fc.fit(data.train, h=2)
paths = fit.sample(100, seed=7)
totals = paths.group_by("model", "cutoff", "sample").agg(pl.col("pred").sum().alias("units"))
threshold = totals.select(pl.col("units").quantile(0.9, interpolation="linear"))
assert paths.height == 3 * 2 * 100
assert totals.height == 100
assert threshold.item() >= 0
```

The sum covers all three series and both days within each sample.
Include the series keys in the group if each store needs its own
threshold. An explicit seed makes repeated runs comparable. With no
override, sampling uses the uncertainty specification's seed.

## Scenario edits

`zk.scenarios.predict` and `zk.scenarios.sample` apply named edits to
future rows. An empty edit mapping calls the original prediction path.
For a nonempty edit, the engine extends the fitted panel and evaluates
each expression within its series in time order. It retains the original
historical values. Edits can target only known and static columns
consumed by the selected models. A named combination qualifies when
a member consumes the column.

`models=` retains the dependencies needed by the selected combinations
and filters the result to the requested names. The scenario label is
categorical. `compare` joins each row to its matching base scenario,
including the sample identifier for paths. It reports the difference
and ratio. A zero denominator gives a null ratio.

`sweep` generates multiplicative edits. `check` reports the fraction
of future values outside the historical numeric range or outside the
observed category set. This comparison uses the pooled history.
`counterfactual` fits at an earlier cutoff, applies the edits, and
joins the original actuals. Its `delta` is `pred - actual`. Treat it
as a model comparison under changed inputs. See the
[scenario tutorial](../tutorials/scenarios.ipynb).
