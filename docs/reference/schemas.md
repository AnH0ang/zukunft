# Frame schemas

## Forecasts

One row describes a series at a predicted timestamp for a given model and
cutoff. The key columns and time column retain the names and dtypes from the
[panel](api/zukunft.md#zukunft.Panel). Repeated forecasts for the same date
can come from overlapping folds. Keep the cutoff and any fold, level,
scenario or sample labels when joining or comparing results.

| Column | Polars dtype | Present when |
| --- | --- | --- |
| Series keys and time | As supplied | Always |
| `model` | Categorical | Always. The requested name remains even when a fallback produced the row |
| `cutoff` | Time dtype | Always. Last time available for the target |
| `step` | UInt32 | Always. Distance from the cutoff in periods. A gap of two starts scoring at step three |
| `pred` | Float64 | Point forecasts and path values |
| `q0.1`, `q0.5`, … | Float64 | One column per requested marginal quantile |
| `actual` | Float64 | Backtests, in-sample predictions and results joined to observations |
| `fold` | UInt32 | Backtests, numbered from zero in chronological order |
| `sample` | UInt32 | Simulated trajectories |
| `scenario` | Categorical | Scenario forecasts |
| `level` | Categorical | Aggregated panels |

Quantile levels must be unique and strictly between zero and one after
rounding to four decimal places. Column names omit trailing zeros. The
forecast sorts the values within each row so the endpoints cannot cross.

Rows sort by keys, model, cutoff and time, followed by any fold, sample
and scenario identifiers. A model call with a sink writes Parquet files
and returns a lazy scan. The model has finished running when the call returns.

## Planning and data quality

These reports are eager Polars data frames. Names in the final column
supplement the grouping columns.

| Report | One row per | Other columns |
| --- | --- | --- |
| [Panel.validate](api/zukunft.md#zukunft.Panel.validate) | Series | `last_target`, `length`, `duplicates`, `gaps`, `off_grid`, `varying_static`, `null_time`, `short`, `lagging` |
| [Panel.profile](api/zukunft.md#zukunft.Panel.profile) | Series | `length`, `zero_share`, `adi`, `cv2` |
| [Split cutoffs](api/splits.md) | `fold` | `cutoff` |
| [Forecaster.inputs](api/zukunft.md#zukunft.Forecaster.inputs) | `model` and `column` | `role` and, on aggregated panels, `bottom_only` |
| [explain](api/zukunft.md#zukunft.explain) | Planned fit | `model`, `fold`, `inner_fold`, `stage` |
| [Fitted.missing](api/zukunft.md#zukunft.Fitted.missing) | Series and time with a missing planned value | `column` within its declared lead |
| [Outlier detection](api/outliers.md#zukunft.outliers.detect) | Series and historical timestamp | `actual`, expected `pred`, thresholds `lower` and `upper`, standardized `score` and Boolean `is_outlier` |
| [Scenario check](api/scenarios.md#zukunft.scenarios.check) | `scenario` and edited `column` | `outside_share`, the fraction outside the training range or set of categories |
| [Hierarchy.matrix](api/zukunft.md#zukunft.Hierarchy.matrix) | Membership in a sum | `level`, grouping dimensions and one `bottom_` column per original key |

The validation counts are unsigned integers. The last five flags
(`varying_static` through `lagging`) are Boolean. A short series has fewer
than two usable observations. A lagging series ends before the latest target
in the panel or has no target.

A profile counts non-null targets. Average demand interval (`adi`) divides
this count by the number of nonzero values. Squared coefficient of variation
(`cv2`) uses the sample standard deviation and mean of the nonzero values.
Undefined ratios are null. A [route](api/zukunft.md#zukunft.Routed) tests
profile columns in the order of its rules.

The hierarchy matrix stores one row for each nonzero contribution from a
bottom series. `total` labels the grand total. Other level names join the
grouping column names with a slash. A null dimension on an aggregate
represents a sum over that dimension. Joins between such tables must match
null keys.

## Fitted reports

| Report | Columns and interpretation |
| --- | --- |
| [report](api/zukunft.md#zukunft.Fitted.report) | Keys and `model` identify the requested fit. `status` is `fitted`, `fallback` or `skipped`. `reason` records a warning or failure. `used` identifies the actual implementation. `checkpoint` and `revision` describe pretrained inputs. Tabular predictions can add an `unseen` count |
| [insample](api/zukunft.md#zukunft.Fitted.insample) | One-step predictions with `actual` on the original scale and a cutoff one period before the row |
| [residuals](api/zukunft.md#zukunft.Fitted.residuals) | The same rows with `residual` equal to `actual` minus `pred` |
| [importance](api/zukunft.md#zukunft.Fitted.importance) | `model` and `feature` names, `step` as UInt32 and `importance` as Float64 for supported estimators |
| [components](api/zukunft.md#zukunft.Fitted.components) | Forecast identifiers and three Float64 contributions named `trend`, `seasonal` and `covariates` for models with a decomposition |

## Fitted state

The [fitted object](api/zukunft.md#zukunft.Fitted) exposes a mapping of names
to data frames. A model has its own name. A transform has the model name,
a dot and the stage name, such as `linear.scale`. A shared stage uses its
own name. Naming the stages independently keeps multiple transformations
of one type distinguishable.

| State | Grouping and stored values |
| --- | --- |
| Statistical model | Series keys, `selected` model, `sigma`, `loglik`, `aic`, lists for `params`, `coefficients`, `levels` and `fitted`, and an opaque binary payload |
| Learned ensemble | Grouping keys, member `model` and Float64 `weight` |
| Direct and multi-output paths | Series, `fold`, `step` and held-out `error` cached under the model name with a `.paths` suffix when paths are requested |
| `conformal` | Inner backtest rows, historical scale, signed `error` and normalized `score`. The score divides the error by the scale |
| `multiplier` | Model and adjustment groups with `_factor`, the ratio of observed to predicted totals. A zero denominator uses one |
| `scale` | `center`, `scale` and Boolean `zero_variance`. A zero or undefined scale is replaced by one |
| `boxcox` and `log1p` | Estimated or fixed `lambda` for Box-Cox and `smearing` for the logarithmic transform |
| `diff` and `auto_diff` | `period`, `order` and a list of recent values in `last` used for inversion |
| `detrend` and `deseasonalize` | `origin` and either `slope` and `intercept` or a list of `seasonal` effects |
| Custom transformation | The explicitly named output columns of its state expressions |

Group columns come from the transform scope. An ungrouped fit stores a
single parameter set. When several columns are scaled or transformed by
Box-Cox, their names prefix the corresponding state columns.
Serialized parameters and columns beginning with an underscore are internal.

The [saved directory](../how-to/persistence.ipynb) contains the specification
in `spec.bin`, a `versions.json` stamp, state tables in `state/`, saved input
frames in `data/` and separate model files in `models/` when needed. Its
contents can include the original observations. Loading the specification
can execute Python code, so only trusted directories are suitable for loading.

## Evaluation and search

| Operation | Output |
| --- | --- |
| [evaluate](api/zukunft.md#zukunft.evaluate) | One row per requested group, with one column per metric or named expression. Rows with null points or actuals are excluded |
| [select](api/zukunft.md#zukunft.select) | The winning score row per group. Model name breaks ties |
| [weights](api/zukunft.md#zukunft.weights) | Group keys, `model` and normalized `weight` |
| [Scenario comparison](api/scenarios.md#zukunft.scenarios.compare) | Forecast rows with `delta` from baseline and `ratio` to baseline. A zero baseline yields a null ratio |
| [Counterfactual](api/scenarios.md#zukunft.scenarios.counterfactual) | Forecast rows with `actual` and `delta` equal to the edited prediction minus the recorded outcome |
| [Tuning trials](api/zukunft.md#zukunft.tune) | `trial` number, `parameters` struct, `folds`, objective `scores`, trial `state` and elapsed `seconds` |
