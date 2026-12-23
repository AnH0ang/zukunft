# DataFrame schemas

## Panel inputs

A [`Panel`](api/zukunft.md#zukunft.Panel) accepts a Polars DataFrame or
LazyFrame with one row per series and timestamp. The column names below
match the bundled AirPassengers dataset. You can [use your own column
names](../getting-started/your-data.md).

| Argument | Example | Requirement |
| --- | --- | --- |
| `keys` | `"id"` | One or more columns that identify each series |
| `time` | `"time"` | A date, datetime, or integer column with regular spacing |
| `target` | `"y"` | One numeric column to predict |
| `freq` | `"1mo"` | The interval between rows in the same series |

Optional inputs can be `static`, `known`, or `observed`. The
[column roles](../explanation/availability.md) determine when the model
can use each value.

zukunft reserves `model`, `cutoff`, `step`, `pred`, `actual`, `fold`,
`sample`, `scenario`, and `level` for results. It also reserves lag names
ending in `_lag` and digits, such as `y_lag12`, and quantile names such
as `q0.9`. Rename or drop these columns in the input frame, even if you
don't plan to use them.

## Forecasts

Each row contains one prediction for a series, time, model, and cutoff.
Overlapping folds can predict the same date more than once. When you
join forecasts, keep the cutoff and any fold, level, scenario, or sample
identifiers.

| Column | Polars type | Meaning |
| --- | --- | --- |
| Series keys and time | As supplied | The original key and time columns |
| `model` | Categorical | The requested model name, even if a fallback made the prediction |
| `cutoff` | Time dtype | Last time available for the target |
| `step` | UInt32 | Distance from the cutoff in periods. With a gap of 2, scoring starts at step 3 |
| `pred` | Float64 | Point forecasts and path values |
| `q0.1`, `q0.5`, … | Float64 | One column per requested marginal quantile |
| `actual` | Float64 | Backtests, in-sample predictions, and results joined to observations |
| `fold` | UInt32 | Backtests, numbered from zero in chronological order |
| `sample` | UInt32 | Simulated trajectories |
| `scenario` | Categorical | Scenario forecasts |
| `level` | Categorical | Aggregated panels |

Quantile levels must be unique and strictly between zero and one after
rounding to four decimal places. Column names omit trailing zeros. The
forecast sorts the values within each row so the endpoints cannot cross.

zukunft sorts forecast rows by keys, model, cutoff, and time, followed by
any fold, sample, and scenario identifiers. With `sink`, zukunft writes
the results to Parquet and returns a LazyFrame that scans the saved files.

## Planning and data quality

Each report returns a Polars DataFrame. The last column lists the fields
in addition to the grouping keys.

| Report | One row per | Other columns |
| --- | --- | --- |
| [`Panel.validate`](api/zukunft.md#zukunft.Panel.validate) | Series | `last_target`, `length`, `duplicates`, `gaps`, `off_grid`, `varying_static`, `null_time`, `short`, `lagging` |
| [`Panel.profile`](api/zukunft.md#zukunft.Panel.profile) | Series | `length`, `zero_share`, `adi`, `cv2` |
| [Split cutoffs](api/splits.md) | `fold` | `cutoff` |
| [`Forecaster.inputs`](api/zukunft.md#zukunft.Forecaster.inputs) | `model` and `column` | `role` and, on aggregated panels, `bottom_only` |
| [`explain`](api/zukunft.md#zukunft.explain) | Planned fit | `model`, `fold`, `inner_fold`, `stage` |
| [`Fitted.missing`](api/zukunft.md#zukunft.Fitted.missing) | Missing value within a column's lead | Series keys, time, and `column` |
| [Outlier detection](api/outliers.md#zukunft.outliers.detect) | Series and historical timestamp | `actual`, expected `pred`, thresholds `lower` and `upper`, standardized `score` and Boolean `is_outlier` |
| [Scenario check](api/scenarios.md#zukunft.scenarios.check) | `scenario` and edited `column` | `outside_share`, the fraction outside the training range or set of categories |
| [`Hierarchy.matrix`](api/zukunft.md#zukunft.Hierarchy.matrix) | Membership in a sum | `level`, grouping dimensions and one `bottom_` column per original key |

In the validation report, `length`, `duplicates`, `gaps`, and `off_grid`
are unsigned counts. The following flags are Boolean.

| Flag | When the flag is true |
| --- | --- |
| `varying_static` | A static column has more than one distinct non-null value for the series. |
| `null_time` | At least one row has no timestamp. |
| `short` | The series has fewer than two usable observations. |
| `lagging` | The series ends before the latest target in the panel or has no target. |

A profile counts non-null targets. Average demand interval (`adi`) divides
this count by the number of nonzero values. Squared coefficient of variation
(`cv2`) uses the sample standard deviation and mean of the nonzero values.
Undefined ratios are null. A [routed forecaster](api/zukunft.md#zukunft.Routed) tests
profile columns in the order of its rules.

The hierarchy matrix stores one row for each nonzero contribution from a
bottom series. `total` labels the grand total. Other level names join the
grouping column names with a slash. A null dimension on an aggregate
represents a sum over that dimension. Joins between such tables must match
null keys.

## Fitted reports

| Report | Columns and interpretation |
| --- | --- |
| [`report`](api/zukunft.md#zukunft.Fitted.report) | Keys and `model` identify the requested fit. `status` is `fitted`, `fallback`, or `skipped`. `reason` records a warning or failure. `used` identifies the actual implementation. `checkpoint` and `revision` describe pretrained inputs. Tabular predictions can add an `unseen` count |
| [`insample`](api/zukunft.md#zukunft.Fitted.insample) | One-step predictions with `actual` on the original scale and a cutoff one period before the row |
| [`residuals`](api/zukunft.md#zukunft.Fitted.residuals) | The same rows with `residual` equal to `actual` minus `pred` |
| [`importance`](api/zukunft.md#zukunft.Fitted.importance) | `model` and `feature` names, `step` as UInt32 and `importance` as Float64 for supported estimators |
| [`components`](api/zukunft.md#zukunft.Fitted.components) | Forecast identifiers and three Float64 contributions named `trend`, `seasonal`, and `covariates` for models with a decomposition |

## Fitted state

The [fitted object](api/zukunft.md#zukunft.Fitted) stores learned values in
`fitted.state`. Each entry maps a name to a DataFrame. Look up a model by
its name, a model transform by a name such as `linear.scale`, and a shared
stage by its own name.

| State | Grouping and stored values |
| --- | --- |
| Statistical model | Series keys, `selected` model, `sigma`, `loglik`, `aic`, lists for `params`, `coefficients`, `levels`, and `fitted`, and an opaque binary payload |
| Learned ensemble | Grouping keys, member `model` and Float64 `weight` |
| Direct and multi-output paths | Series, `fold`, `step` and held-out `error` cached under the model name with a `.paths` suffix when paths are requested |
| `conformal` | Inner backtest rows, historical scale, signed `error` and normalized `score`. The score divides the error by the scale |
| `multiplier` | Model and adjustment groups with `_factor`, the ratio of observed to predicted totals. A zero denominator uses one |
| `scale` | `center`, `scale`, and Boolean `zero_variance`. A zero or undefined scale is replaced by one |
| `boxcox` and `log1p` | Estimated or fixed `lambda` for Box-Cox and `smearing` for the logarithmic transform |
| `diff` and `auto_diff` | `period`, `order`, and a list of recent values in `last` used for inversion |
| `detrend` and `deseasonalize` | `origin` and either `slope` and `intercept` or a list of `seasonal` effects |
| Custom transformation | The explicitly named output columns of its state expressions |

Group columns come from the transform scope. An ungrouped fit stores a
single parameter set. When several columns are scaled or transformed by
Box-Cox, their names prefix the corresponding state columns.
Serialized parameters and columns beginning with an underscore are internal.

### Saved models

Only load [saved models](../how-to/persistence.ipynb) from trusted sources.
Loading a model can execute Python code. A saved directory can also
contain the original observations.

| Path | Contents |
| --- | --- |
| `spec.bin` | Forecast specification |
| `versions.json` | Python and package versions |
| `state/` | Fitted state tables |
| `data/` | Input data |
| `models/` | Separate model files, when needed |

## Evaluation and search

| Operation | Output |
| --- | --- |
| [`evaluate`](api/zukunft.md#zukunft.evaluate) | One row per requested group, with one column per metric or named expression. zukunft excludes rows with a null `pred` or `actual` |
| [`select`](api/zukunft.md#zukunft.select) | The best finite score per group. Model name breaks ties |
| [`weights`](api/zukunft.md#zukunft.weights) | Group keys, `model` and normalized `weight` |
| [Scenario comparison](api/scenarios.md#zukunft.scenarios.compare) | Forecast rows with `delta` from baseline and `ratio` to baseline. A zero baseline yields a null ratio |
| [Counterfactual](api/scenarios.md#zukunft.scenarios.counterfactual) | Forecast rows with `actual` and `delta` equal to the edited prediction minus the recorded outcome |
| [Tuning trials](api/zukunft.md#zukunft.tune) | `trial` number, `parameters` struct, `folds`, objective `scores`, trial `state`, and elapsed `seconds` |
