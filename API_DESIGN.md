# API_DESIGN.md

`zukunft`, imported as `zk`, is a forecasting library for Polars 2. Its public surface is three things: a `Panel` that pairs one long `LazyFrame` with declared column roles, a `Forecaster` that maps names to models, and one prediction schema that every tool reads. Everything else is a Polars expression, a Polars frame, or a function between them.

Four choices shape the design. Roles are plain column names with one masking primitive. Each model owns its transforms and features. Calls that run models return eager `DataFrame`s. Statistical models run as Rust expression plugins inside the query plan.

The document specifies objects, signatures, naming rules and schemas. It then shows how each call is built from Polars plans and what each part costs to build.

## At a glance

A panel and a forecaster go in, and every result comes back as a `DataFrame` in one schema.

```python
import polars as pl
import zukunft as zk
from lightgbm import LGBMRegressor

panel = zk.Panel(
    pl.scan_parquet("sales/*.parquet"),
    keys=["store", "sku"],
    time="date",
    freq="1d",
    target="sales",
    static=["region"],
    known=["price", "promo"],
    observed=["footfall"],
)

gbm = zk.models.Direct(
    LGBMRegressor(),
    features=[
        zk.lags("sales", 1, 7, 28),
        zk.lag("sales", 1).rolling_mean(28).alias("ma28"),
        zk.lag("footfall", 1),
        pl.col("date").dt.weekday().alias("weekday"),
    ],
    transforms=[
        zk.transforms.log1p(),
        zk.transforms.scale("standard", by=panel.keys),
    ],
)

fc = zk.Forecaster(
    {
        "ets": zk.models.AutoETS(season=7),
        "gbm": gbm,
        "blend": zk.models.Ensemble("ets", "gbm"),
    },
    uncertainty=zk.uncertainty.conformal(cv=4),
)

q = [0.1, 0.5, 0.9]
cv = zk.splits.expanding(h=28, folds=5)
mase = zk.metrics.mase(season=7)

bt = zk.backtest(fc, panel, cv, quantiles=q)  # trains here; pl.DataFrame
scores = zk.evaluate(bt, [mase], by="model", panel=panel)

fitted = fc.fit(panel, h=28, quantiles=q)  # trains here
pred = fitted.predict()  # predicts here; pl.DataFrame
```

*Diagram: A panel and a forecaster go in; every result has one schema (objects and calls · two inputs, one output schema)*

`fit` and `backtest` read the same panel and forecaster. The two tinted frames share one schema, which is why one set of tools reads both.

Every call that runs a model runs once, when called. A backtest frame is a prediction frame plus `actual` and `fold`, so metrics, plots, reconciliation and scenarios all read one schema.

The four lines that carry the design:

- `zk.Panel(...)` declares what each column is, once.
- `zk.lag("sales", 7)` is the only new expression; every Polars method follows it.
- `transforms=` and `features=` sit on the model that uses them, so `ets` and `gbm` share a forecaster.
- `zk.backtest` is `fc.forecast(panel.as_of(cutoff), h)` mapped over cutoffs, with actuals joined on.

## Scope

zukunft forecasts panels of regular, single-target time series on one machine, with statistical, tabular and neural models behind one interface. It targets the latest Polars release, which was 2.2 when this was written.

Out of scope:

- **Distributed execution.** `forecast` is stateless and splits by key when no stage reads across series, so any scheduler can run it per partition.
- **Non-forecasting tasks.** Classification, regression and clustering of time series.
- **Serving, scheduling and monitoring.** A `Fitted` object saves to files; deployment and drift checks belong to the user’s platform.
- **Causal inference** beyond `zk.scenarios.counterfactual`.
- **Irregular series and custom calendars.** `freq` is required, and business or fiscal calendars are not modelled. Such data uses an integer time column.
- **Several targets per panel and forecast vintages.**

## Design principles

Eight rules settle every API question in this design.

1. **One frame, declared once.** Long format only. Column roles are declared on the panel, never repeated per model or per call.
2. **Availability is the only covariate question.** A role says when a column’s values are known. Masking, backtests and model inputs follow from it.
3. **Polars first.** Features, metrics, scenario edits, predicates and custom transforms are Polars expressions. The library adds only what Polars lacks. What Polars does in one line gets a recipe, not a wrapper.
4. **The cutoff is data.** `panel.as_of(cutoff)` is the only way the library hides the future. A fit, a backtest fold, a hold-out and a counterfactual are the same call on different cutoffs.
5. **State is a frame.** Anything learned that is not network weights or a third-party estimator is a Polars frame: transform parameters, fitted statistical models, conformal scores, ensemble weights.
6. **Data work is lazy; model work is eager.** Preprocessing, transforms and features compile into one lazy plan per model. A call that trains or predicts runs when it is called and returns a `DataFrame`.
7. **Models own their transforms and features; specs are values.** Transforms and features belong to the model that uses them. Every spec is immutable: `replace` returns a variant, and `fit` returns a new object.
8. **Nothing silent, nothing assumed.** No inferred roles, no assumed row order, no dropped covariate, no substituted model without a row in a report. A problem is an error or a row in a report frame, never a warning.

Model, uncertainty method, split and metric are independent axes. A combination either works or fails at bind time with a reason.

## Conventions

Every name and signature follows the rules in this section, so a reader who knows one call can guess the next.

### Vocabulary

| Term         | Meaning                                                                                                                            |
| ------------ | ---------------------------------------------------------------------------------------------------------------------------------- |
| series       | One combination of key values                                                                                                      |
| cutoff       | The last timestamp a forecast may read. Not called origin or start                                                                 |
| horizon, `h` | The number of steps forecast                                                                                                       |
| step         | Distance from the cutoff in units of `freq`; 1 is the first step after it                                                          |
| fold         | One cutoff of a split. Not called window                                                                                           |
| role         | When a column’s values are known: `static`, `known`, `observed` or `target`. Not called exogenous or regressor                     |
| stage        | An object in `preprocessing`, `transforms`, `uncertainty` or `adjustments`                                                         |
| model        | An entry of `zk.models`                                                                                                            |
| estimator    | The regressor that a tabular model wraps                                                                                           |
| kernel       | A Rust expression plugin that fits or predicts one series inside a Polars plan                                                     |
| forecaster   | Anything with `fit` and `forecast`: `Forecaster`, `Tuned`, `Routed`                                                                |
| state        | A frame learned at fit, held in `fitted.state`                                                                                     |
| bind         | Resolving a forecaster against a panel’s schema, before any data is read                                                           |
| length       | An int counting steps of `freq`. A duration string is accepted where it converts to whole steps: `"4w"` is 28 steps at `freq="1d"` |

### Names

| Rule                                                                                                             | Example                                                                                                                                                                      |
| ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| PascalCase for objects that are held and have methods; lowercase for functions and stages                        | `zk.Panel`, `zk.Forecaster`, `zk.Tuned`, `zk.models.Direct`; `zk.backtest()`, `zk.transforms.log1p()`                                                                        |
| A stage lives in the namespace named after its argument                                                          | `preprocessing=[zk.preprocessing.fill_gaps()]`, `transforms=[zk.transforms.log1p()]`, `uncertainty=zk.uncertainty.conformal()`, `adjustments=[zk.adjustments.clip(lower=0)]` |
| Expression builders sit at top level, as `pl.col` does, and take column names                                    | `zk.lag`, `zk.lags`, `zk.fourier`, `zk.holidays`, `zk.window`, `zk.history`, `zk.across`                                                                                     |
| Top-level verbs act on panels, forecasters and frames                                                            | `zk.backtest`, `zk.evaluate`, `zk.select`, `zk.explain`, `zk.tune`, `zk.combine`, `zk.load`                                                                                  |
| Every other sub-namespace holds one kind of thing                                                                | `zk.splits`, `zk.metrics`, `zk.spaces`, `zk.ts`, `zk.outliers`, `zk.scenarios`, `zk.plots`, `zk.datasets`, `zk.testing`                                                      |
| One name, one thing                                                                                              | `features=` is the argument; the frame is `fc.training_frame(panel, model)`                                                                                                  |
| Every spec has `replace`                                                                                         | `panel.replace(freq="1w")`, `fc.replace(models={...})`, `gbm.replace(transforms=[])`                                                                                         |
| The fitted object is called `fitted` in every example                                                            | `fitted = fc.fit(panel, h=28)`                                                                                                                                               |
| Models that should appear in the output are combined by name; a model that is an implementation detail is nested | `Ensemble("ets", "gbm")`; `Bag(Direct(est))`                                                                                                                                 |
| Column names are fixed, reserved, and mean the same in every frame                                               | `model`, `cutoff`, `step`, `pred`, `actual`, `fold`, `sample`, `scenario`, `level`, `q0.1`; lag columns are `{column}_lag{k}`                                                |

### Parameters

One word per concept, with the same type everywhere.

| Parameter                            | Meaning                                                                              | Takes                                                                                                 |
| ------------------------------------ | ------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `h`                                  | Horizon                                                                              | A length                                                                                              |
| `season`                             | Seasonal period                                                                      | A length; a list for several seasonalities                                                            |
| `by`                                 | Grouping                                                                             | Column names; `panel.keys` for per series; `None` is one group. Never a keyword string                |
| `on`                                 | Columns a stage acts on                                                              | Column names or a Polars selector; the target by default                                              |
| `method`                             | Which algorithm a stage or model uses                                                | A string; the first positional argument of `scale` and `impute`                                       |
| `cv`                                 | Inner or outer validation                                                            | A split, or an int n for n expanding folds at the fit horizon                                         |
| `quantiles`                          | The only way to ask for uncertainty                                                  | Probabilities between 0 and 1; `zk.interval(0.8)` returns `[0.1, 0.9]`                                |
| `metric`                             | What to score by                                                                     | A `zk.Metric`, which carries a name, an expression and a direction; never a string                    |
| `history`, `min_history`, `lookback` | How much past to train on; the least a series needs; the rows a recursive loop keeps | A length                                                                                              |
| `gap`, `stride`, lags and windows    | Spans along the time axis                                                            | A length                                                                                              |
| `where`                              | Which series                                                                         | A Polars predicate over key and `static` columns                                                      |
| `seed`                               | Every stochastic call                                                                | An int; the default is a seed fixed at fit, so repeated calls agree                                   |
| `sink`                               | Where a model call writes a result too large for memory                              | A directory; the result is written as Parquet in batches of series and returned as a `LazyFrame` scan |
| `name`                               | Names a stage and its state                                                          | A string, unique within a model or a forecaster                                                       |

### Execution and return types

The return type says whether work has run.

| Calls                                                                                                                                                         | When they run          | Return                                                             |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- | ------------------------------------------------------------------ |
| `panel.as_of`, `panel.extend`, `panel.aggregate`, `panel.replace`, `panel.featurize`, `fc.training_frame`                                                     | Lazy                   | `Panel` or `LazyFrame`                                             |
| `zk.evaluate`, `zk.select`, `zk.weights`, `zk.combine`, `zk.with_actual`, `zk.override`, `zk.scenarios.compare`                                               | As their input does    | A `DataFrame` for a `DataFrame`, a `LazyFrame` for a `LazyFrame`   |
| `panel.validate()`, `panel.profile()`, `cv.cutoffs(panel)`, `fc.inputs(panel)`, `zk.explain()`, `fitted.report()`, `fitted.missing()`, `zk.scenarios.check()` | Collect a small report | `DataFrame`                                                        |
| `fc.fit`, `zk.tune`                                                                                                                                           | Run once, when called  | `Fitted`, a result object                                          |
| `fc.forecast`, `fitted.predict`, `fitted.sample`, `zk.backtest`, `zk.scenarios.predict`, `zk.scenarios.sample`, `zk.scenarios.counterfactual`                 | Run once, when called  | `DataFrame`; with `sink=`, a `LazyFrame` scan of the written files |

Result frames come back sorted by key columns, `model`, `cutoff` and time.

### Diagnostics

An error surfaces at the earliest of three moments that its inputs allow.

| Moment       | What is checked                                        | Examples                                                                                                                                  |
| ------------ | ------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------- |
| Construction | Everything a spec can check alone                      | Duplicate model names; an `Ensemble` that names an unknown member; `diff` with `uncertainty=native()`                                     |
| Bind         | The spec against the panel’s schema, with no data read | A feature named like a panel column; `zk.lag` on a `known` column; a recursive model that reads an observed lag without `observed="hold"` |
| Run          | The data                                               | Series that end apart with no `cutoff=`; a null `known` value inside the horizon; a transform that produces infinity                      |

Every message names the stage and the fix. `zk.explain(fc, panel, h=28)` runs the first two checks and returns the fits that would run, without training.

Everything else that depends on the data lands in a report: `panel.validate()` for the data, `fc.inputs(panel)` for which model receives which column, and `fitted.report()` for what happened to each series and model.

## Data contract

The library accepts exactly one shape: a long `LazyFrame` with one row per series and timestamp, paired with the role of each column in a `Panel`.

```python
panel = zk.Panel(
    frame,  # pl.LazyFrame (a DataFrame is made lazy)
    keys=["store", "sku"],  # one or more columns identify a series
    time="date",  # Date, Datetime or integer
    freq="1d",  # Polars duration string; "1i" for an integer column
    target="sales",
    static=["region", "category"],
    known=["price", "promo", "temp_forecast"],
    observed=["footfall", "returns"],
    lead={"temp_forecast": 7},  # known for 7 steps past the cutoff, null beyond
    delay={"returns": 2},  # arrives 2 steps late
    weight=None,  # optional sample-weight column
    cutoff=None,  # needed only when series end on different timestamps
)
```

A `Panel` is a frozen pair of a frame and names. It holds no data of its own, and `panel.frame` is the `LazyFrame` for any Polars operation.

### Roles

Four roles cover every kind of covariate, and each is defined by one fact: whether its values are known after the cutoff.

| Role       | Varies over time | Known after the cutoff | Examples                                     |
| ---------- | ---------------- | ---------------------- | -------------------------------------------- |
| `static`   | No               | Yes                    | Region, product category, store size         |
| `known`    | Yes              | Yes                    | Planned price, promotions, holidays          |
| `observed` | Yes              | No                     | Footfall, measured weather, competitor price |
| `target`   | Yes              | No, it is predicted    | Sales                                        |

`keys`, `time` and `weight` name columns too, but they are not covariates: no model receives them as inputs.

### Availability

Every time-varying column is readable up to the cutoff plus an offset, counted in steps. Roles set the default offset, and `lead=` and `delay=` refine it.

| Column                           | Readable through                               |
| -------------------------------- | ---------------------------------------------- |
| `static`, `known`                | No limit                                       |
| `known` with `lead={col: n}`     | Cutoff + n; a null inside the lead is an error |
| `observed`, `target`             | Cutoff                                         |
| `observed` with `delay={col: n}` | Cutoff − n                                     |

*Diagram: Only static and known columns can be read after the cutoff (column availability · what is readable before and after the cutoff)*

A model forecasting from the cutoff reads the filled bars only. The dashed parts are why `target` and `observed` columns enter features only through `zk.lag`.

`panel.as_of(cutoff)` returns a panel in which every column is null after its limit and whose `cutoff` is set. It is the library’s only masking code: fit, backtest, hold-out and counterfactual all call it, so a late feed cannot look fresh in evaluation. A late target needs no entry, because `gap=` in a split reproduces it.

Each model family consumes the roles in its own way:

| Model family            | `static`        | `known`                                              | `observed`            |
| ----------------------- | --------------- | ---------------------------------------------------- | --------------------- |
| Statistical, per series | Not used        | Regressors, when the model lists them in `known=`    | Not used              |
| Tabular, global         | Feature columns | Feature columns at the predicted time; leads allowed | Through `zk.lag` only |
| Neural, global          | Static inputs   | Past and future inputs                               | Past inputs only      |

### Rules

- **Names, not positions.** Roles take column names or Polars selectors, such as `known=cs.starts_with("promo_")`. Selectors are resolved once, against `frame.collect_schema()`, when the `Panel` is built. A column claimed by two roles is an error, and nothing is inferred from column order or from leftover columns.
- **Roles read back as names.** `panel.keys`, `panel.static`, `panel.known` and `panel.observed` are tuples of column names. They go wherever Polars takes names: `by=panel.keys`, `pl.col(*panel.known)`, `cs.by_name(*panel.known)`.
- **Dtype carries the rest.** Categorical, Enum, String and Boolean columns are categorical; numeric columns are numeric. An integer code that is really a category must be cast first.
- **Row order means nothing.** The frame may arrive in any order. Every computation orders by `time` within `keys`, and no call depends on how the frame was sorted.
- **The future is part of the frame.** Rows after the cutoff are the future. `known` columns filled there are the future covariates, so there is no second frame. `predict` adds any future rows that are missing.
- **The cutoff is explicit when series end apart.** If every series has its last target on the same timestamp, that timestamp is the cutoff. Otherwise the panel must say `cutoff="latest"` (the latest one), `cutoff="series"` (each series from its own last target) or a timestamp. Without it `fit` raises, and `validate()` lists the series that lag.
- **A null target is not the future.** Only rows after the cutoff are forecast. A null at or before it is a missing value for `preprocessing` to handle.
- **A regular grid.** After `preprocessing`, each series has exactly one row per step of `freq`. `fit` checks this and raises with the `validate()` report; `zk.preprocessing.fill_gaps()` restores it.
- **Unassigned columns pass through.** They are not in the frame that features and models see.
- **One target per panel.** Several targets become several series: unpivot and add the variable name to `keys`.
- **Reserved names.** A panel column cannot carry the name of an output column or end in `_lag{k}`.
- **Missing future values are an error.** If a `known` column is null inside the horizon, `predict` raises and `fitted.missing()` lists the series and dates.

### Reshaping is Polars

Other layouts are reshaped with Polars before or after the panel is built. `panel.replace` swaps the frame or a role and checks the schema again.

```python
frame = pl.concat([history, plan], how="diagonal")  # future prices, promos
frame = frame.join(stores, on="store", how="left")  # a static table

weekly = panel.replace(  # a coarser frequency
    frame=(
        panel.frame.sort("date")
        .group_by_dynamic("date", every="1w", group_by=panel.keys)
        .agg(
            pl.col("sales", "footfall").sum(),
            pl.col("price").mean(),
            pl.col("promo").max(),
            pl.col("region").first(),
        )
    ),
    freq="1w",
)
```

### Panel members

| Member                                                                                 | Returns          | Purpose                                                                                                             |
| -------------------------------------------------------------------------------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------- |
| `panel.frame`                                                                          | `LazyFrame`      | The data, for any Polars operation                                                                                  |
| `panel.keys`, `.time`, `.freq`, `.target`, `.static`, `.known`, `.observed`, `.cutoff` | Names and values | The declaration, read back                                                                                          |
| `panel.replace(**changes)`                                                             | `Panel`          | A new frame or new roles; the schema is checked again                                                               |
| `panel.as_of(cutoff)`                                                                  | `Panel`          | Null every column after its availability limit and set the cutoff                                                   |
| `panel.extend(h)`                                                                      | `Panel`          | Add the future rows missing up to `h` steps after the cutoff                                                        |
| `panel.aggregate(hier, covariates=)`                                                   | `Panel`          | Add the aggregated series of each hierarchy level                                                                   |
| `panel.featurize(features, step=1)`                                                    | `LazyFrame`      | The frame that features are evaluated in, with the features added                                                   |
| `panel.validate()`                                                                     | `DataFrame`      | Report duplicates, gaps, off-grid timestamps, each series’ last target, short series and `static` columns that vary |
| `panel.profile()`                                                                      | `DataFrame`      | One row per series: length, share of zeros, demand interval and variability                                         |

`validate` and `profile` are the only members that collect data.

## Features

A feature is a plain Polars expression, declared on the tabular model that uses it. The library adds one builder, `zk.lag`, three reduction scopes, and helpers for the two things Polars lacks.

```python
features = [
    # the past of the target and of observed columns: zk.lag, then any Polars method
    zk.lags("sales", 1, 7, 14, 28),
    zk.lag("sales", 364),  # same weekday last year
    zk.lag("sales", 1).rolling_mean(28).alias("ma28"),
    pl.mean_horizontal(zk.lags("sales", 7, 14, 21, 28)).alias("same_weekday_4w"),
    zk.lag("footfall", 1).rolling_std(7).alias("footfall_sd7"),
    # static and known columns, and time itself: plain pl.col, leads allowed
    (pl.col("price") / pl.col("price").rolling_mean(28)).alias("price_ratio"),
    pl.col("promo").shift(-1).alias("promo_tomorrow"),
    pl.col("date").dt.weekday().alias("weekday"),
    pl.col("date").dt.month().alias("month"),
    (pl.col("date") == pl.col("date").dt.month_end()).alias("is_month_end"),
    # what Polars lacks
    zk.fourier("date", season=365.25, order=3),
    zk.holidays("date", country="DE"),
    # reductions in another scope
    zk.window(zk.ts.sample_entropy(zk.lag("sales", 1)), 56),
    zk.across(zk.lag("sales", 1).mean().alias("category_mean"), by=["category"]),
]
```

### The lag builder

`zk.lag(column, k)` returns `pl.col("{column}_lag{k}")`: a reference to a lag column that the library builds. It is an ordinary expression, so every Polars method can follow it. `zk.lags(column, *ks)` returns a list of such references, one per k, for every place where Polars takes several expressions.

- **The only door.** Features are evaluated on a frame that holds keys, time, the `static` and `known` columns and the lag columns. The raw `target` and `observed` columns are not in it, so `pl.col("sales")` fails and `pl.all()` cannot pick them up.
- **One clamp rule.** A lag never reads past what is available. For a row s steps after the cutoff, `zk.lag(c, k)` holds the value `max(k, s)` steps before the row, and `max(k, s + n)` for a column delayed by n. Lag 7 stays weekly-aligned at step 3; lag 1 becomes lag 3, the freshest value available.
- **One list serves every strategy.** Recursive, direct and multi-output models read the same list. The model decides which step the clamp uses. A list that should serve several panels is a function of the column name.
- **Names only.** `column` is the target or an `observed` column, and `k` is an int of 1 or more. To lag a derived quantity, add it to the frame with Polars and declare it `observed`.

### How features are evaluated

- **Per series, in time order.** Each feature is evaluated as `expr.over(keys, order_by=time)`. A feature therefore carries no `.over()` of its own; `zk.across` is the way to reduce over other series. Bind rejects a feature that carries one.
- **Not inspected.** The library does not parse what follows a lag. It reads only `expr.meta.root_names()`, to find the lag columns to build, and `expr.meta.output_name()`, for the feature’s name.
- **The future is not in the frame.** At prediction time the panel is `as_of` the cutoff, so an expression that reaches forward, such as `zk.lag("sales", 1).shift(-1)`, reads nulls. It cannot flatter a backtest. It does skew training, and `zk.testing.check_leakage(fc, panel)` finds it.
- **In order.** Features are evaluated in list order, so a feature can read an earlier one by name.
- **Names.** A lag column keeps its name, and helpers and `zk.ts` calculators name their own output. An expression that changes values needs `.alias()`. Two features with one name, or a feature named like a panel column, fail at bind.
- **Roles are inputs already.** `static` and `known` columns enter a tabular model as they are; `features` only adds derived columns. `exclude=` on the model removes one. The fitted object records each model’s input columns, and predicting on new data checks them.
- **Keys and time are in the frame, not in the model.** A feature may derive from them: `pl.col("store").alias("store_id")` gives the estimator series identity, and `pl.int_range(pl.len()).alias("age")` counts steps since the series began.
- **Inspectable.** `panel.featurize(features, step=3)` returns the lazy feature frame for step 3. `fc.training_frame(panel, model="gbm")` adds preprocessing, transforms and the target, and `fc.inputs(panel)` says which model receives which column.

### Scopes

A reduction needs a scope, and three functions name it. Each takes a reducing expression or a list of them, and each maps to one Polars context.

| Scope           | Written as                 | One value per       | Reduces over                                                                  | Polars context                                           |
| --------------- | -------------------------- | ------------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------- |
| Trailing window | `zk.window(expr, n)`       | Row                 | The n rows of the series that end at the row; `n=None` takes every row so far | `rolling(index_column, period, group_by=keys).agg(expr)` |
| Series history  | `zk.history(expr)`         | Series and cutoff   | The training rows of the series, recomputed in every fold                     | `group_by(keys).agg(expr)` on rows up to the cutoff      |
| Across series   | `zk.across(expr, by=None)` | Timestamp and group | The series of the group at that timestamp; `by=None` takes all series         | `expr.over(time, *by)`                                   |

Polars’ own `rolling_*` and `cum_*` methods stay the fast path for simple statistics; `zk.window` is for reductions they lack, such as a `zk.ts` calculator. A series-history feature describes the series, not the row, so it suits shape descriptors such as entropy, not levels.

### Helpers

| Helper                                       | Returns                                  | Adds                                                                                                                                                                                                                                                                                                                                                                                 |
| -------------------------------------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `zk.lag(column, k), zk.lags(column, *ks)`    | `pl.Expr`; a list of them from `zk.lags` | References to lag columns                                                                                                                                                                                                                                                                                                                                                            |
| `zk.fourier(time, season, order)`            | List of `pl.Expr`                        | Sine and cosine terms of the time column                                                                                                                                                                                                                                                                                                                                             |
| `zk.holidays(time, country, distance=False)` | List of `pl.Expr`                        | A holiday indicator; with `distance=True`, steps to the next holiday and since the last                                                                                                                                                                                                                                                                                              |
| `zk.window`, `zk.history`, `zk.across`       | A scoped feature                         | The three reduction scopes                                                                                                                                                                                                                                                                                                                                                           |
| `zk.ts.*`                                    | Reducing `pl.Expr`                       | The [tsfresh calculators](https://tsfresh.readthedocs.io/en/main/text/list_of_features.html) as plain functions: each takes a column name or an expression, with tsfresh names and parameters. Presets `zk.ts.minimal`, `zk.ts.efficient` and `zk.ts.comprehensive` return lists, and `zk.ts.relevant(features, fdr=0.05)` keeps those that pass tsfresh’s FRESH filter in each fold |

`zk.fourier`, `zk.holidays` and `zk.ts` return plain expressions over the columns they are given, so they also work in any Polars query outside zukunft.

Calendar parts need no helper, because `pl.col("date").dt` has them. For indicator columns, cast a part to a categorical dtype, such as `pl.col("date").dt.to_string("%a").cast(pl.Categorical)`. An estimator without native categoricals receives it one-hot encoded.

## Preprocessing and transforms

Two kinds of stage shape the target before a model sees it: `preprocessing` fixes history for every model, and `transforms` rescale the target for one model and are undone on the way out.

The pipeline always runs in this order:

1. `panel.as_of(cutoff)`: hide what is not yet known.
2. `preprocessing`, once per forecaster: fill gaps, impute, treat outliers. History only, never inverted.
3. `transforms`, per model: log, difference, scale. Stateful and invertible.
4. `features`, per tabular model: Polars expressions. Never inverted.
5. The model: fit or predict.
6. The inverse of `transforms`, per model.
7. `uncertainty`, then `adjustments`, once per forecaster: calibrate, multiply, clip, round, reconcile.

### Preprocessing

```python
preprocessing = [
    zk.preprocessing.fill_gaps(),  # restore the regular grid
    zk.preprocessing.impute("linear"),  # nulls in the target
    zk.preprocessing.censor(when=pl.col("stock") == 0),  # stockouts
    zk.preprocessing.outliers(zk.outliers.hampel(window=28, sigmas=4), method="clip"),
    zk.preprocessing.with_columns(pl.col("price").forward_fill()),  # any per-series expression
]
```

- **Cutoff-aware.** Preprocessing runs after `as_of`, so it sees data up to the cutoff only and is learned again in every fold. An interpolation can never bridge to a future value.
- **Flags, not deletions.** `censor(when=)` and `mask(start, end)` flag rows. A flagged row is never a training target and has a null `actual` in a backtest.
- **Expressions welcome.** `zk.preprocessing.with_columns(*exprs)` evaluates any expressions per series, in time order, on rows at or before the cutoff.
- **Stateless fixes belong upstream.** A fix that reads only its own row is plain Polars, applied before the panel is built.

### Transforms

A transform learns its parameters on the training rows, is applied before features, and is inverted on every prediction, quantile and sample.

```python
transforms = [
    zk.transforms.log1p(),  # stateless
    zk.transforms.diff(7),  # seasonal difference
    zk.transforms.scale("standard", by=panel.keys),  # per series; by=None for one set
]
```

- **Built in:** `log1p`, `boxcox`, `diff`, `auto_diff`, `detrend`, `deseasonalize`, and `scale` with `"standard"`, `"minmax"`, `"robust"`, `"robust_mad"` or `"mean_abs"`. `auto_diff(max_diffs=, season=)` picks the number of differences per series, and `season="auto"` also finds the period.
- **Scope:** `by=` takes grouping columns, `panel.keys` for per series, or `None` for one set of parameters. `scale("mean_abs", window=28)` instead divides each row’s target and target lags by the series mean over the 28 steps before its cutoff, so a global model learns shapes, not levels.
- **Not only the target:** `on=` takes column names or a Polars selector, for example `zk.transforms.scale("standard", on=panel.known)`. Only numeric columns are scaled, and only the target is inverted.
- **State is a frame.** Parameters are one row per group, so applying and inverting are joins. `fitted.state["gbm.scale"]` shows them; a second `scale` on one model needs `name=`.
- **Finite values only.** `fit` raises when a transform or feature produces NaN or infinity, for example a log after centring. A zero-variance group gets a scale of 1 and a row in `fitted.report()`.
- **Quantiles.** A transform that maps each value on its own inverts `pred`, every quantile and every sample path directly. `diff` sums forecasts along the path, so with `diff` quantiles must come from `zk.uncertainty.conformal` or `zk.uncertainty.bootstrap`, which work on the original scale. Other methods fail at construction, and so does `Direct(steps=[...])`.
- **Back-transform bias.** `zk.transforms.log1p(bias="smearing")` corrects the mean after a log transform, which otherwise comes back close to a median.

### A custom transform is three expressions

Most transforms map each value on its own, given a few numbers learned per group. Such a transform is three Polars expressions.

```python
centre = zk.transforms.custom(
    state=[pl.col("sales").median().alias("med")],  # aggregated per group over the training rows
    apply=pl.col("sales") - pl.col("med"),  # sees the row and the state columns
    invert=pl.col("sales") + pl.col("med"),  # run on pred, each quantile, each sample
    by=panel.keys,
    name="centre",
)
```

- **The output name of `apply` is the column it transforms**, exactly as in `with_columns`.
- **`state` is an aggregation.** It runs as `group_by(by).agg(state)` on rows up to the cutoff, and its result is the stage’s state frame.
- **`invert` names the same column.** The library presents `pred`, each quantile and each sample path under that name in turn.
- **`invert` must be increasing,** so that quantiles stay quantiles. `zk.testing.check_transform(stage, panel)` checks the round trip and the direction.

A transform whose inverse depends on the path, such as a difference, implements the frame protocol instead. The built-in stages use the same two forms.

```python
class Transform(Protocol):
    name: str

    def fit(self, panel: zk.Panel) -> pl.LazyFrame: ...  # the state
    def apply(self, frame: pl.LazyFrame, state: pl.LazyFrame) -> pl.LazyFrame: ...
    def invert(self, frame: pl.LazyFrame, state: pl.LazyFrame) -> pl.LazyFrame: ...
```

## Models

Every forecasting method is a model in `zk.models`. Statistical, tabular, neural and combined models share one dict, and each carries its own transforms and features.

```python
feats = [zk.lags("sales", 1, 7, 28), pl.col("date").dt.weekday().alias("weekday")]
scaled = [zk.transforms.log1p(), zk.transforms.scale("standard", by=panel.keys)]

models = {
    # statistical: Rust kernels, one fit per series inside the query plan
    "snaive": zk.models.SeasonalNaive(season=7),
    "ets": zk.models.AutoETS(season=7),
    "arimax": zk.models.AutoARIMA(season=7, known=["price", "promo"]),
    "croston": zk.models.Croston(),
    # tabular: the multi-step strategy is the model, the regressor its estimator
    "gbm_rec": zk.models.Recursive(LGBMRegressor(), features=feats, transforms=scaled, lookback=56),
    "gbm_dir": zk.models.Direct(LGBMRegressor(), features=feats, transforms=scaled, block=7),
    "ridge": zk.models.Direct(Ridge(), features=feats, transforms=scaled, block="all"),
    # neural and pretrained: optional extras
    "nhits": zk.models.NHITS(context=180),
    "chronos": zk.models.Chronos("amazon/chronos-2"),
    # combinations name other models, whatever their transforms
    "blend": zk.models.Ensemble("ets", "gbm_dir"),
}
```

- **Every model takes `transforms=`** and has `replace`. Sharing transforms and features between models is a Python variable, as `feats` and `scaled` above.
- **Statistical.** Univariate and local, fitted per series in parallel. They use `known` columns only when the model lists them in `known=`.
- **Tabular.** Each takes an estimator: any object with `fit` and `predict`. It is cloned before every fit and receives role columns plus `features`, never keys or time.
- **Neural and pretrained.** They read roles directly: static inputs, past inputs, future inputs. Training settings live on the model.

The full list of models is under Models and methods to implement.

### Statistical models

Statistical models are Rust kernels registered as Polars [expression plugins](https://docs.pola.rs/user-guide/plugins/expr_plugins/), so a fit is part of the query plan.

- **Fit is an aggregation.** `group_by(keys).agg(kernel.fit(y, X))` returns one struct per series: parameters, final states and residual scale. Polars runs the groups on its own thread pool, without the GIL.
- **The fitted model is a frame.** `fitted.state["ets"]` has one row per series. It saves as Parquet, joins on keys and can be read without zukunft.
- **Predict is an expression.** `kernel.predict(state, h, X)` maps each state row to h rows of `pred` and quantiles. Simulation, in-sample values and components are further expressions over the same state.
- **New data without a refit.** `kernel.update(state, y)` runs the fitted recursions over new observations with the parameters fixed. `predict(data=...)` uses it.

### Tabular models

| Model                            | Estimators fitted | How step s is predicted                                                    |
| -------------------------------- | ----------------- | -------------------------------------------------------------------------- |
| `Recursive(est)`                 | 1                 | The one-step estimator runs h times and feeds its predictions back as lags |
| `Direct(est)`                    | h                 | Estimator s predicts step s; lags clamp at s                               |
| `Direct(est, block=7)`           | h / 7, rounded up | One estimator per block of 7 steps; lags clamp at the block’s last step    |
| `Direct(est, block="all")`       | 1                 | One estimator for every step; no lag is fresher than h                     |
| `Direct(est, steps=[7, 14, 28])` | 3                 | Only the listed steps are fitted and predicted                             |
| `MultiOutput(est)`               | 1                 | Features as of the cutoff; one estimator emits all h steps                 |

A block trades freshness for fewer fits: every step of a block reads lags as old as its last step. Training rows do not multiply, because each panel row is one training row per estimator.

Recursion feeds predictions back, so each step evaluates the features again on the tail of every series. Two arguments make that explicit:

- **`lookback=n`** keeps the last n rows of each series in the loop. `fit` evaluates the features on the full history and on the tail, and raises if the last row differs. A lookback that is too short cannot pass. `lookback=None` keeps the whole history: always correct, slower.
- **`observed="hold"`** is required when a feature uses an observed lag. Recursion can feed back the target but not an `observed` column, whose future never arrives, so observed lags freeze at the cutoff under the clamp rule. The estimator was trained on fresh lags, so accuracy falls as the step grows. Without the argument the forecaster fails at bind, and the message names `zk.models.Direct`.

Every tabular model takes the same options:

| Option                                   | Effect                                                                                                                                                       |
| ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `features=[...]`                         | Derived input columns                                                                                                                                        |
| `transforms=[...]`                       | Target transforms, inverted on the way out                                                                                                                   |
| `by=["region"]`                          | One estimator per value of key or `static` columns, trained in parallel. `min_series=` merges partitions too small to train alone                            |
| `history=730`                            | Limits training rows to the last 730 steps before each cutoff                                                                                                |
| `exclude=["brand"]`                      | Role or feature columns the estimator does not receive                                                                                                       |
| `dropna=False`                           | Keeps rows with null lags, for estimators that handle nulls                                                                                                  |
| `weight=zk.recency(half_life=90)`        | A Polars expression over the training frame; multiplies the panel’s `weight` column                                                                          |
| `early_stopping=zk.splits.holdout(h=28)` | Stops on the last `h` steps before the cutoff, cut from the training rows, then refits on all rows with the rounds found. `refit_full=False` skips the refit |
| `monotone={"price": -1}`                 | Monotone constraints                                                                                                                                         |
| `fit_kwargs=`, `dtype=`                  | Estimator-specific fit arguments; features are handed over as float32 by default                                                                             |

Native categoricals, early stopping, monotone constraints and quantile objectives need an adapter. The library ships adapters for LightGBM, XGBoost, CatBoost and scikit-learn, and asking any other estimator for one of these fails at construction.

An estimator without native categoricals receives `Enum` and `Categorical` columns one-hot encoded. A category unseen in training becomes null and is counted in `fitted.report()`. Rows flagged by `zk.preprocessing.censor` or `zk.preprocessing.mask` are never used as training targets.

### Neural models

Neural models are implemented in zukunft on PyTorch and Lightning, and installed as `zukunft[torch]`. They wrap no other forecasting library. One trainer serves every architecture, so a class adds only its network.

```python
zk.models.NHITS(
    context=180,  # input window, in steps
    loss="quantile",
    scaler="robust",
    max_updates=2000,
    batch_size=256,
    learning_rate=1e-3,
    early_stopping=zk.splits.holdout(h=28),
    seed=0,
    device="auto",
)
```

- **Shared trainer.** Window sampling from the panel, batching, losses, window scalers, early stopping and checkpoints are written once. Every architecture takes the same training options: `max_updates=`, `batch_size=`, `learning_rate=`, `early_stopping=`, `seed=` and `device=`.
- **Updates, not steps.** `max_updates=` counts gradient updates. A step is always a time step.
- **Named hyperparameters.** Each class lists its own hyperparameters in its signature. An unknown keyword argument raises; nothing is passed through.
- **Early stopping** works as for tabular models: it stops on the last `h` steps before the cutoff, then refits on all rows with the number of updates found. `refit_full=False` skips the refit.
- **Inputs.** A class reads the roles its architecture supports, and `fc.inputs(panel)` shows which columns each model receives.

### Pretrained models

Each pretrained model has its own class, named after the model. The first argument is the checkpoint: a hub id or a local path.

```python
zk.models.Chronos("amazon/chronos-2", context=512)
zk.models.TimesFM("google/timesfm-2.5-200m-pytorch")
zk.models.TimeGPT()  # hosted: the data goes to an API
```

- **One class per model family.** Versions and sizes are checkpoints of the same class, so `Chronos` loads Chronos-2 and Chronos-Bolt alike. A model that has no class yet is added through the model protocol below.
- **Zero-shot.** `fit` trains nothing. It loads the weights and keeps the last `context=` steps of each series, and `predict` runs the model on them.
- **Pinned.** `revision=` pins the checkpoint, and `fitted.report()` records the checkpoint and revision that ran.
- **Inputs.** A class reads the roles its checkpoint supports. Roles it cannot read are left out, and `fc.inputs(panel)` shows which columns each model receives.
- **Quantiles.** A checkpoint emits its own quantile levels. A requested level between two of them is interpolated, and one outside their range raises.
- **Optional extras.** A class imports its model’s package only when it is used, installed as `zukunft[chronos]`, `zukunft[timesfm]` and so on.
- **Hosted models.** `TimeGPT` sends the series to the Nixtla service instead of running locally. It reads the key from `api_key=` or `NIXTLA_API_KEY`, and it is the only model whose data leaves the machine.

### Combined models

| Model                                                                 | Combines                                                                      |
| --------------------------------------------------------------------- | ----------------------------------------------------------------------------- |
| `Ensemble(*names, method="mean")`                                     | Named members with fixed weights: `"mean"`, `"median"` or `"trimmed"`         |
| `Ensemble(*names, method="inverse_error", metric=mase, by=..., cv=3)` | Weights proportional to one over the error, learned on an inner backtest      |
| `Ensemble(*names, method="best", metric=mase, by=panel.keys, cv=3)`   | The best member per group, chosen on an inner backtest                        |
| `Stack(*names, meta=Ridge(positive=True), cv=5)`                      | A regressor over out-of-fold member forecasts                                 |
| `Bag(model, seeds=5)`                                                 | Copies of one model trained with different seeds, averaged                    |
| `Residual(base=model, model=model)`                                   | A statistical base model, and a tabular model trained on its in-sample errors |
| `Hurdle(classifier, regressor)`                                       | Zero-heavy demand: whether there is demand, then how much                     |

- **Any members.** Members are combined on the original scale, after each has inverted its own transforms, so their transforms may differ.
- **Honest by construction.** Learned weights come from an inner backtest on the training rows, so an ensemble backtests like any other model.
- **Grain.** `by=` sets where weights differ: `None` for one set, `panel.keys` per series, `["step"]` per step, or other grouping columns.
- **Weights are a frame.** `fitted.state["blend"]` holds keys, `model` and `weight` for the ensemble named `blend`.
- **Quantiles.** The same weights apply to each quantile column.
- **Members stay visible.** The ensemble is one more value of `model` in the output.

Prediction frames from separate runs combine with two frame functions:

```python
w = zk.weights(bt, metric=mase, by=["store", "sku"], panel=panel)
combo = zk.combine(pred, w, name="blend")  # model = "blend"
```

### Adding a model

A new model implements one of two small protocols, both in Polars types. The library owns grouping, ordering, parallelism and the output schema.

```python
class LocalModel(Protocol):  # one series at a time, in Python
    capabilities: zk.Capabilities  # roles, quantiles and sampling supported

    def fit(
        self, y: pl.Series, X: pl.DataFrame | None, *, h: int, quantiles: Sequence[float] | None
    ) -> dict[str, Any]: ...
    def predict(
        self,
        state: dict[str, Any],
        X: pl.DataFrame | None,
        *,
        h: int,
        quantiles: Sequence[float] | None,
    ) -> pl.DataFrame: ...


class GlobalModel(Protocol):  # all series at once
    capabilities: zk.Capabilities

    def fit(
        self, batches: Iterator[zk.Batch], *, h: int, quantiles: Sequence[float] | None
    ) -> Any: ...
    def predict(
        self, state: Any, batch: zk.Batch, *, h: int, quantiles: Sequence[float] | None
    ) -> pl.DataFrame: ...
```

- **Local state is a row.** `fit` returns a dict of values Polars can store. The library stacks the dicts into the model’s state frame, one row per series.
- **Predictions are named columns.** `predict` returns `pred` and one column per quantile: h rows for a local model; key columns, time and those columns for a global one.
- **`zk.Batch`** holds one `DataFrame` for a set of series, plus the panel’s roles. `batch.windows(context, h)` gives the arrays a network trains on.
- **Compiled models register a kernel.** `zk.models.kernel(fit=, predict=, capabilities=)` takes two expression functions and is treated like a built-in statistical model.
- **Capabilities are checked early.** `capabilities` also says whether the model must know `h` and the quantiles when it is fitted. The forecaster checks it at construction, and `zk.testing.check_model(model)` exercises the protocol.

## The forecaster

A `Forecaster` is an immutable description of named models and the stages they share. `fit` returns a separate `Fitted` object, and every call that returns forecasts returns a `DataFrame`.

```python
zk.Forecaster(
    models,                               # dict of name -> model
    *,
    preprocessing=(),                     # zk.preprocessing.*: fix history, shared by all models
    uncertainty=zk.uncertainty.native(),  # or conformal(), bootstrap(), quantile_regression()
    adjustments=(),                       # zk.adjustments.*: multiplier, clip, round, reconcile
    fallback=None,                        # model used where another fails
    min_history=None,                     # shorter series go to the fallback
)
```

| Call                                                                                                 | Returns             | Notes                                                                                                                                                 |
| ---------------------------------------------------------------------------------------------------- | ------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- |
| `fc.fit(panel, h, quantiles=None)`                                                                   | `Fitted`            | Trains. `h` and `quantiles` are fit-time facts: direct, neural, conformal and quantile-regression models cannot train without them                    |
| `fc.forecast(panel, h, quantiles=None, where=None, sink=None)`                                       | `DataFrame`         | Fit and predict without keeping fitted models                                                                                                         |
| `fc.training_frame(panel, model, step=1)`                                                            | `LazyFrame`         | One model’s training frame, to inspect or sink to Parquet                                                                                             |
| `fc.inputs(panel)`                                                                                   | `DataFrame`         | Which model receives which column, and from which role or feature                                                                                     |
| `fc.replace(**changes)`                                                                              | `Forecaster`        | A variant, for tuning and comparison                                                                                                                  |
| `zk.explain(fc, panel, h=None, cv=None)`                                                             | `DataFrame`         | Runs the construction and bind checks and lists every fit that would run: model, fold, inner fold and the stage that asks for it. Trains nothing      |
| `fitted.predict(h=None, quantiles=None, data=None, where=None, sink=None)`                           | `DataFrame`         | Defaults to the fitted `h` and `quantiles`. Asking for more than was fitted raises unless every model can serve it. `data` is a newer panel; no refit |
| `fitted.sample(n, h=None, seed=None, dependence="joint", errors="bootstrap", where=None, sink=None)` | `DataFrame`         | Sample paths, with a `sample` column                                                                                                                  |
| `fitted.insample()`, `fitted.residuals()`                                                            | `DataFrame`         | In-sample one-step values                                                                                                                             |
| `fitted.report()`                                                                                    | `DataFrame`         | One row per series and model: fitted, fallback or skipped, with the reason                                                                            |
| `fitted.missing(h=None)`                                                                             | `DataFrame`         | Null `known` values inside the horizon                                                                                                                |
| `fitted.state`                                                                                       | dict of `DataFrame` | Fitted statistical models, transform parameters, conformal scores and ensemble weights                                                                |
| `fitted.importance()`                                                                                | `DataFrame`         | Feature importance per model and step                                                                                                                 |
| `fitted.components()`                                                                                | `DataFrame`         | Trend, seasonal and covariate parts of the forecast, for models that decompose; other models raise                                                    |
| `fitted.save(path)`, `zk.load(path)`                                                                 | `None`, `Fitted`    | Parquet state, model files and the serialized spec, stamped with library versions                                                                     |

State keys follow one rule. A model’s own state is keyed by its name, a transform’s by `"{model}.{stage}"`, and a forecaster-level stage’s by the stage name: `fitted.state["ets"]`, `fitted.state["gbm.scale"]`, `fitted.state["conformal"]`.

`zk.Tuned` and `zk.Routed` are forecasters too: they offer `fit` and `forecast`, and `zk.backtest` accepts them.

### Output schema

`predict`, `forecast` and `backtest` return the same columns, long over models.

| Column              | Type            | Meaning                                                                              |
| ------------------- | --------------- | ------------------------------------------------------------------------------------ |
| Key columns         | As in the panel | Series identity                                                                      |
| Time column         | As in the panel | Timestamp being predicted                                                            |
| `model`             | Categorical     | Model name. Not an Enum, so frames from different forecasters concatenate            |
| `cutoff`            | Time dtype      | Last timestamp the forecast could read                                               |
| `step`              | UInt32          | Steps between `cutoff` and the predicted timestamp; with `gap=2` the first step is 3 |
| `pred`              | Float64         | Point forecast                                                                       |
| `q0.1`, `q0.5`, ... | Float64         | One column per requested quantile                                                    |
| `actual`            | Float64         | Backtests only: the raw target, before `preprocessing`                               |
| `fold`              | UInt32          | Backtests only                                                                       |
| `sample`            | UInt32          | Sample paths only                                                                    |
| `scenario`          | Categorical     | `zk.scenarios` output only                                                           |
| `level`             | Categorical     | Panels built with `panel.aggregate` only                                             |

- **Row identity.** A row is identified by the key columns, time, `model` and `cutoff`, plus `sample` and `scenario` where present. Folds whose stride is shorter than `h` repeat a timestamp, so aggregations over a backtest frame group by `fold` too.
- **No meaning in column names** beyond the quantile level. Comparing models is a `group_by("model")`.
- **Quantile columns.** The name is the level rounded to four decimals, so `1 - 0.9` gives `q0.1`. Values are sorted within each row, so quantiles never cross. The layout is wide, one column per level, so an interval metric reads both ends from one row.
- **Substitutions are reported.** When `fallback` produces a row, `model` keeps the requested name and `fitted.report()` lists the series, the reason and the model that ran.

### Execution

- **One lazy plan per model, up to the model.** `as_of`, preprocessing, transforms and features compile into a single query. Columns no model reads are never loaded from Parquet.
- **Kernels run inside the plan.** A statistical fit is an aggregation, so it runs on Polars’ own threads. The library collects it in batches of series, so memory is bounded by the batch and not by the panel.
- **Estimators and networks are the boundary.** A tabular training frame is collected as float32 and handed to the estimator. Estimators that train incrementally receive batches.
- **Model work runs once.** `fit`, `forecast`, `predict`, `sample`, `backtest` and `tune` do their work when called and hand back the result. `sink="dir/"` writes it as Parquet in batches of series and returns a scan.
- **`where=` limits the work.** Only the selected series are forecast. When a stage reads across series (`zk.across`, reconciliation, joint sample paths), every series is computed and the result is filtered.
- **Recursion is the one eager loop.** It runs step by step over all series together, on the `lookback` rows of each.
- **No call depends on row order.** Polars 2 collects lazy queries with the streaming engine, which does not keep row order through joins and group-bys. Every per-series step orders by time explicitly, and results are sorted on the way out.

```python
# forecasts one store; the others are never computed
fitted.predict(where=pl.col("store") == "A")
```

## Probabilistic forecasts

Every model answers the same request, `quantiles=[...]`, and the method that produces the uncertainty is chosen separately from the model.

```python
fitted = fc.fit(panel, h=28, quantiles=[0.05, 0.5, 0.95])
pred = fitted.predict()
paths = fitted.sample(n=500, seed=7)  # adds a `sample` column
```

| `uncertainty=`                         | Works with                                                                                                        | Produces                                              | Needs at fit                       |
| -------------------------------------- | ----------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------- | ---------------------------------- |
| `zk.uncertainty.native()` (default)    | Statistical models with analytic intervals; neural models with a quantile or distribution loss; pretrained models | Quantiles, and samples where the model has them       | The quantiles, for a quantile loss |
| `zk.uncertainty.quantile_regression()` | Tabular estimators with a quantile objective, inside a `Direct` model                                             | One model per quantile                                | The quantiles                      |
| `zk.uncertainty.conformal(cv=4)`       | Any model                                                                                                         | Quantiles calibrated per step from backtest residuals | `h`                                |
| `zk.uncertainty.bootstrap(n=500)`      | Statistical and recursive models                                                                                  | Sample paths from resampled residuals                 | Nothing                            |

- **One vocabulary.** Quantiles between 0 and 1, everywhere, including detectors and plots. `zk.interval(0.8, 0.95)` expands to the matching quantile pairs. No call takes `level`, `coverage` or `alpha`.
- **One method per forecaster.** It applies to every model. A combined model combines its members’ quantiles, except under `conformal`, which calibrates every model on the inner backtest, combined ones included.
- **No silent fallback.** Asking a model for quantiles it cannot produce raises an error that names the methods above.
- **Conformal is a backtest and a group-by.** The inner backtest yields scores per model and step, and their quantiles are joined to the forecast. The scores are `fitted.state["conformal"]`.
- **Calibration survives transforms.** Conformal scores are computed on the original scale, after `transforms` are inverted and `adjustments` are applied.
- **Enough residuals.** Conformal pools scaled residuals across series, and `by=` narrows the pool. A quantile q needs at least 1 / min(q, 1 − q) residuals per pool and step; fewer raises.
- **Conformal variants.** `method="distribution"`, the default, builds forecast paths from the backtest errors and takes their quantiles; `"error"` takes quantiles of the errors directly. `transfer=` adapts the scores when `predict(data=...)` brings new series.
- **Sample paths for sums.** Quantiles cannot be added over time or over series. Weekly totals and hierarchy totals aggregate `fitted.sample` paths instead.
- **Scored like point forecasts.** `pinball`, `crps`, `coverage` and `winkler` are metrics like any other and read the quantile columns.

### Sample paths

`fitted.sample(n, h=None, seed=None, dependence="joint", errors="bootstrap")` returns the usual schema plus a `sample` column, n times the forecast rows. With `sink=` the paths are written in batches of series.

| Model family                                                   | Where its paths come from                                                   |
| -------------------------------------------------------------- | --------------------------------------------------------------------------- |
| Statistical                                                    | The fitted model simulated forward with resampled or parametric errors      |
| Recursive tabular                                              | A residual drawn at each step and fed back through the lags                 |
| Direct tabular, and any model under `zk.uncertainty.conformal` | A past multi-step error path from the inner backtest, added to the forecast |
| Neural with a distribution loss                                | Draws from the predicted distribution                                       |

- **Dependence.** `"joint"`, the default, draws the same dates for every series, which keeps their co-movement. Totals across series and reconciled quantiles need it. `"independent"` draws for each series alone and is cheaper.
- **Error model.** `errors="bootstrap"` resamples residuals and works for every model family. `"normal"`, `"t"`, `"laplace"`, `"skew_normal"` and `"ged"` fit a distribution to the residuals, and only statistical models accept them.
- **Seed.** Without `seed=`, paths use the seed stored at fit, so two calls return the same paths.

## Evaluation

A split is a frame of cutoffs, a backtest is `forecast` mapped over those cutoffs with actuals joined on, and a metric is a named Polars expression with a direction.

```python
cv = zk.splits.expanding(h=28, folds=5, stride=28)
# or zk.splits.sliding(h=28, folds=5, history=730)
cv.cutoffs(panel)  # DataFrame: fold, cutoff

bt = zk.backtest(fc, panel, cv, refit=True, quantiles=q)

mase = zk.metrics.mase(season=7)
scores = zk.evaluate(
    bt,
    [zk.metrics.mae(), mase, zk.metrics.pinball(), zk.metrics.coverage(0.1, 0.9)],
    by=["model", "step"],
    panel=panel,
)

# best model per series, as a frame to join on
per_series = zk.evaluate(bt, [mase], by=["model", "store", "sku"], panel=panel)
best = zk.select(per_series, metric=mase, by=["store", "sku"])

# two forecasters in one comparison; their model names must differ
both = pl.concat([bt, zk.backtest(other, panel, cv, quantiles=q)])
```

### A backtest in five lines

```python
def backtest(fc, panel, cv, quantiles=None):
    folds = []
    for fold, cutoff in cv.cutoffs(panel).iter_rows():
        pred = fc.forecast(panel.as_of(cutoff), h=cv.h, quantiles=quantiles)
        folds.append(zk.with_actual(pred, panel).with_columns(fold=pl.lit(fold, pl.UInt32)))
    return pl.concat(folds)
```

This is the implementation, less `refit=False`, `gap=`, `insample=` and `sink=`. The only masking is `as_of`, so a backtest fold sees exactly what a production fit at that cutoff would see.

### Splits and backtests

- **Cutoffs are panel-wide.** Each fold has one cutoff for every series, so a global model never trains on dates that another series is tested on. A custom split is any frame with `fold` and `cutoff`. Adding key columns gives per-series cutoffs, which are accepted only when every model is local.
- **Roles do the masking.** After each cutoff, `target` and `observed` are hidden and `known` stays, each by its availability limit.
- **`refit` is True, False or n.** With `True`, every stage is learned on the training part of each fold: preprocessing, transform parameters, models and calibration. `False` or `n` reuses everything learned and only moves the data forward, as in statsforecast and mlforecast.
- **`gap=`** leaves steps between the cutoff and the first scored step, for publication delays.
- **Actuals are raw.** `actual` is the target before `preprocessing`. Rows flagged by `zk.preprocessing.censor` or `zk.preprocessing.mask` have a null `actual` and are not scored.
- **In-sample values.** `insample=True` also keeps each fold’s in-sample values.
- **The cost is visible.** `zk.explain(fc, panel, cv=cv)` lists every fit before any runs, because the inner folds of conformal, ensembles and tuning multiply the outer ones.

### Metrics

- **A metric is a value.** `zk.Metric` holds a name, an expression and a direction, and the built-ins live in `zk.metrics`. `zk.select`, `zk.tune` and `Ensemble` read the direction, so coverage or skill is never minimised by accident.
- **Its expression is plain Polars.** `mase.expr` aggregates over `actual`, `pred`, the quantile columns and, for scaled metrics, `scale`. It works in any `group_by().agg()`.
- **A custom metric is one line.** `zk.evaluate` also accepts a bare aliased expression, and `zk.metrics.custom(expr, lower_is_better=True)` gives it a direction.
- **Rows are pooled.** `zk.evaluate` is a `group_by(by).agg(metrics)`. For the mean of per-series scores, evaluate per series first, then average.
- **Scaled metrics need the panel.** `mase` and other scaled metrics read a `scale` column: the in-sample error of the seasonal naive forecast up to each row’s cutoff. `zk.evaluate(..., panel=panel)` computes and joins it, and raises without the panel. A zero scale gives a null score, never infinity.

```python
bias = (pl.col("pred") - pl.col("actual")).mean().alias("bias")
scores = zk.evaluate(bt, [bias, mase], by="model", panel=panel)
```

### Hold-out by hand

`panel.as_of` is the train and test split. The future rows stay in the frame with the target and `observed` columns nulled, so `predict` finds the future covariates exactly as in a backtest fold.

```python
cutoff = date(2026, 11, 22)
train = panel.as_of(cutoff)

pred = fc.fit(train, h=28).predict()
scored = zk.with_actual(pred, panel)  # the backtest schema, without `fold`
zk.evaluate(scored, [mase], by="model", panel=panel)

test = panel.frame.filter(pl.col("date") > cutoff)  # the held-out rows, if needed
```

- **A cutoff from a split.** `zk.splits.holdout(h=28).cutoffs(panel)` returns the cutoff 28 steps before the panel’s own.
- **Gaps and short series.** `gap=` works as in a split, and `min_history=` on the forecaster sends short series to the fallback.
- **One call instead.** `zk.backtest(fc, panel, zk.splits.holdout(h=28))` fits, predicts and joins actuals in one step.

## Tuning and routing

Tuning is Optuna-native: `build` receives an `optuna.Trial` and returns a `Forecaster`, `zk.objective` scores it with a backtest, and the study is an ordinary Optuna study.

```python
import optuna


def build(trial: optuna.Trial) -> zk.Forecaster:
    n_lags = trial.suggest_int("lags", 7, 56)
    power = trial.suggest_categorical("power", ["log1p", "boxcox"])
    gbm = zk.models.Direct(
        LGBMRegressor(num_leaves=trial.suggest_int("leaves", 15, 255, log=True)),
        features=zk.lags("sales", *range(1, n_lags + 1)),
        transforms=[
            zk.transforms.log1p() if power == "log1p" else zk.transforms.boxcox(),
            zk.transforms.scale("standard", by=panel.keys),
        ],
    )
    return fc.replace(models={"gbm": gbm})


# the primitive: an ordinary Optuna objective
objective = zk.objective(build, panel, cv, metric=mase)
study = optuna.create_study(direction=objective.direction, pruner=optuna.pruners.MedianPruner())
study.optimize(objective, n_trials=50)

# the shortcut: creates the study, optimizes, adds a Polars view
result = zk.tune(build, panel, cv, metric=mase, n_trials=50)
result.study  # the optuna.Study
result.trials  # DataFrame: trial, parameters, score per fold, state, seconds
result.best  # the best Forecaster, rebuilt with FixedTrial

# the forecaster: the search runs inside fit
auto = zk.Tuned(build, cv=3, metric=mase, n_trials=30)
bt = zk.backtest(auto, panel, cv)  # scores the whole procedure
```

- **A real trial.** Every `suggest_*` method and conditional search space works. Categorical choices are names or numbers, and `build` maps them to objects.
- **Everything is tunable.** A trial returns a whole `Forecaster`, so models, estimators, transforms, features and the uncertainty method are searched the same way.
- **An ordinary objective.** Samplers, pruners, storage, `n_jobs`, timeouts and callbacks work unchanged. `zk.tune` creates a study in the metric’s direction, or takes one with `study=`.
- **Folds are pruning steps.** After each fold the objective reports the mean score so far, so any Optuna pruner can end a losing trial early.
- **Rebuilding the best.** `build(optuna.trial.FixedTrial(study.best_params))` returns the winning `Forecaster`. Forecasters are never stored in the study, so any Optuna storage works.
- **Several metrics.** A list of metrics makes the objective return one value per metric, and `result.pareto` rebuilds the forecasters on the Pareto front.
- **Nested evaluation.** `zk.Tuned` searches inside each outer fold, so the outer score includes the search and is not flattered by selection.
- **Dependency.** Optuna comes with `zukunft[tune]`; the core does not need it.

`zk.spaces` holds default search spaces: one function per supported estimator and per neural architecture, such as `zk.spaces.lightgbm(trial)`. Each takes the trial and returns an estimator or a model to use inside `build`.

### Choosing a model per series

Three tools choose a model per series, and they differ in when the choice is made.

| Tool                                                | Chooses                                           | Honest in a backtest                |
| --------------------------------------------------- | ------------------------------------------------- | ----------------------------------- |
| `zk.select(scores, metric, by)`                     | After a backtest, from its scores                 | No: the same folds chose and scored |
| `Ensemble(..., method="best", by=panel.keys, cv=3)` | Inside `fit`, on an inner backtest                | Yes                                 |
| `zk.Routed(...)`                                    | By a rule over the series profile, with no search | Yes                                 |

```python
fc = zk.Routed(
    (pl.col("zero_share") > 0.5, intermittent),
    (pl.col("length") < 56, baselines),
    default=tabular,
)
```

Rules are Polars predicates over the columns of `panel.profile()`. They are evaluated at each cutoff, so a series can change route as it grows.

## Hierarchies and reconciliation

A hierarchy is a list of grouping levels, the aggregated series live in the same frame as the bottom series, and reconciliation is the last adjustment, which makes each model’s forecasts add up.

```python
hier = zk.Hierarchy(
    [],  # grand total
    ["region"],
    ["store"],
    ["category"],  # crossed with the store path
    ["store", "sku"],  # bottom level: the panel keys
)

levels = panel.aggregate(
    hier,
    method="sum",
    covariates={"price": "mean", "promo": "max", "footfall": "sum"},
)

fc = zk.Forecaster(
    {"ets": zk.models.AutoETS(season=7)},
    adjustments=[
        zk.adjustments.reconcile(hier, method="mint_shrink", nonnegative=True),
    ],
)
pred = fc.fit(levels, h=28).predict()  # coherent at every level
```

- **One frame, like SQL grouping sets.** `aggregate` adds a row per aggregated series and timestamp, with a `level` column. Key columns that a level does not use are null there.
- **Null keys need null-safe joins.** The library’s own joins match nulls. A user join on key columns needs `nulls_equal=True`, or the aggregated rows drop out.
- **Covariates need a rule.** Each covariate takes the aggregation named in `covariates=`, as a method name or a Polars expression. Unnamed ones are absent at upper levels, and `fc.inputs` reports it.
- **Crossed groupings are allowed.** Levels do not have to nest, so region and category can both sit above the bottom level. `top_down` and `middle_out` need nested levels and fail at construction otherwise.
- **Reconcile last.** A stage after `reconcile` would break coherence, so the forecaster rejects it at construction.
- **Non-negative forecasts.** `nonnegative=True` sets negative bottom-level values to zero and sums the upper levels again.
- **Per model.** Each value of `model` is reconciled on its own and must cover every series of the hierarchy. To use different models at different levels, pick one per series first, then reconcile.
- **Coherent quantiles.** Quantiles do not add up across series. Probabilistic reconciliation runs on joint sample paths: each path is reconciled, then quantiles are taken per level.
- **The summing matrix is a frame.** `hier.matrix(panel)` returns parent keys and bottom keys in long form.

| `method=`                    | Uses                               | Notes                                                                                                                                          |
| ---------------------------- | ---------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- |
| `"bottom_up"`                | Bottom forecasts                   | Upper levels are sums; a `group_by` per level                                                                                                  |
| `"top_down"`                 | Top forecast and shares            | `shares="historical"` or `"forecast"`                                                                                                          |
| `"middle_out"`               | One middle level                   | `level=["store"]`                                                                                                                              |
| `"ols"`, `"wls_struct"`      | All levels                         | No residuals needed                                                                                                                            |
| `"wls_var"`, `"mint_shrink"` | All levels and in-sample residuals | Error covariance is refit in every fold. `mint_shrink` holds a covariance of every series, so its memory grows with the square of their number |

The same stage works on a prediction frame, including one concatenated from several forecasters: `zk.adjustments.reconcile(hier, method="bottom_up").apply(pred)`. On a bare frame only `bottom_up`, `ols` and `wls_struct` are available, because the other methods need history or residuals from a fit. Scores by level are `zk.evaluate(bt, metrics, by=["model", "level"])`.

## Scenarios and what-if

All what-if analysis lives in `zk.scenarios`: a scenario is a named set of Polars expressions that edit values after the cutoff, and each function that forecasts returns the usual frame plus a `scenario` column.

```python
s = {
    "base": {},
    "price_cut": {"price": pl.col("price") * 0.9},
    "promo_week2": {
        "promo": pl.when(pl.col("date").is_between(d1, d2)).then(1).otherwise(pl.col("promo")),
    },
}

pred = zk.scenarios.predict(fitted, s, quantiles=[0.1, 0.9])
paths = zk.scenarios.sample(fitted, s, n=1000, seed=7)
diff = zk.scenarios.compare(pred, base="base")  # adds delta and ratio
zk.scenarios.check(fitted, s)  # extrapolation report
```

| Function                                     | Returns      | Purpose                                                                             |
| -------------------------------------------- | ------------ | ----------------------------------------------------------------------------------- |
| `predict(fitted, s, h=None, quantiles=None)` | `DataFrame`  | Forecasts per scenario                                                              |
| `sample(fitted, s, n, h=None, seed=None)`    | `DataFrame`  | Sample paths per scenario, with shared random draws                                 |
| `compare(pred, base)`                        | As its input | Difference and ratio to the base scenario                                           |
| `check(fitted, s)`                           | `DataFrame`  | Share of edited values outside the training range, per scenario and column          |
| `sweep(column, factors)`                     | `dict`       | Scenarios that scale one column, one per factor, named like `price_x0.9`            |
| `counterfactual(fc, panel, cutoff, edits)`   | `DataFrame`  | Fit `panel.as_of(cutoff)`, predict the period under the edits, compare with actuals |

- **One prediction path.** `predict` runs `fitted.predict(data=edited)` once per scenario. The `base` scenario, an empty edit, always equals plain `fitted.predict()`.
- **Fixed schema for production calls.** `fitted.predict` and `fitted.sample` take no scenario argument. Only this namespace adds the `scenario` column.
- **Future only.** Edits are evaluated per series, in time order, over the whole frame. Only rows after the cutoff take the result, so history is never rewritten.
- **What can be edited.** `static` and `known` columns. An `observed` column has no future values to edit; a column with an assumed future path is declared `known`.
- **Features follow.** Derived features such as `price_ratio` are recomputed from the edited frame, because they are expressions.
- **No refit.** Every scenario runs on the same fitted models, and `sample` uses the same random draws for each, so differences come from the edit alone.
- **Nothing silent.** If a scenario edits a column that a requested model does not receive, the call raises and names both. `models=[...]` restricts the run.
- **Runners.** `sweep` builds scenarios and runs nothing, so `predict` stays the only runner. `counterfactual` is a one-cutoff backtest plus one scenario.

A scenario shows what the model learned from history, which is an association and not always a causal effect. Constraints that keep responses plausible belong to the model, as `monotone=` on a tabular model.

## Supporting namespaces

The rest of the surface fits the same arguments and frames, so none of it adds a concept.

| Area                | Members                                                                                                                                                                                                                     | Contract                                                                                                                                                                                                                                                                                                                                |
| ------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `zk.preprocessing`  | `fill_gaps()`, `impute(method)`, `censor(when=)`, `mask(start, end)`, `outliers(detector, method=)`, `with_columns(*exprs)`                                                                                                 | Go in `preprocessing`. They see data up to the cutoff only and are learned again in every fold                                                                                                                                                                                                                                          |
| `zk.transforms`     | `log1p`, `boxcox`, `diff`, `auto_diff`, `detrend`, `deseasonalize`, `scale`, `custom(state, apply, invert)`                                                                                                                 | Go in a model’s `transforms` and are inverted on `pred`, quantiles and samples                                                                                                                                                                                                                                                          |
| `zk.adjustments`    | `multiplier(by=, cv=)`, `clip(lower=, upper=)`, `round()`, `reconcile(hier, method=)`                                                                                                                                       | Go in `adjustments` and act on `pred`, quantiles and samples                                                                                                                                                                                                                                                                            |
| `zk.outliers`       | Detectors `hampel(window, sigmas)`, `zscore(window, sigmas)`, `stl(season, sigmas)`, `model(fc, quantiles=)`; `detect(panel, detector)`                                                                                     | `detect` returns key columns, time, `actual`, `pred`, `lower`, `upper`, `score` and `is_outlier`. `pred` is the value the detector expected. `lower` and `upper` are its thresholds, which are not quantile levels. `model` flags actuals outside a forecaster’s backtest quantiles, so a spike explained by a promotion is not flagged |
| `zk.metrics`        | `mae`, `mase`, `pinball`, `crps`, `coverage`, `winkler`, `cost(under, over)`, `skill(vs=)`, `custom(expr)`                                                                                                                  | `zk.Metric` values: a named expression with a direction                                                                                                                                                                                                                                                                                 |
| Intermittent demand | `zk.models.Croston`, `ADIDA`, `IMAPA`, `TSB`, `Hurdle`                                                                                                                                                                      | Models like any other                                                                                                                                                                                                                                                                                                                   |
| Overrides           | `zk.override(pred, frame)`                                                                                                                                                                                                  | Manual values, scored as one more `model`                                                                                                                                                                                                                                                                                               |
| Explanations        | `fitted.importance()`, `fitted.components()`                                                                                                                                                                                | Feature importance per model and step; trend, seasonal and covariate parts of models that decompose                                                                                                                                                                                                                                     |
| `zk.testing`        | `check_model(model)`, `check_leakage(fc, panel)`, `check_transform(stage, panel)`                                                                                                                                           | `check_leakage` builds the features twice, on the full data and on `panel.as_of(cutoff)`, and fails where the rows of the horizon differ. Series-history features are exempt                                                                                                                                                            |
| `zk.plots`          | `series`, `seasonal`, `decomposition`, `acf`, `demand_classes`, `gaps`, `importance`, `residuals`, `backtest`, `accuracy`, `leaderboard`, `calibration`, `forecast`, `paths`, `scenarios`, `sweep`, `hierarchy`, `outliers` | Each takes a standard frame, a `Panel` or a `Fitted` and returns an Altair chart. `where=`, `n=` and `worst=` choose series, and `by=` takes what `zk.evaluate` takes. Installed as `zukunft[plots]`                                                                                                                                    |
| `zk.datasets`       | `air_passengers`, `m1`, `m3`, `m4`, `m5`, `vn1`, `vn2`, `tourism`, `monash`, `long_horizon`, `hierarchical`, `synthetic`, `catalog()`                                                                                       | Each loader returns a dataset with `panel`, `train`, `test`, `h`, `season`, `metrics` and `info`. Data comes from the original publisher, is checked against a pinned checksum and cached as Parquet                                                                                                                                    |
| Tracking            | `log=` callback on `zk.backtest` and `zk.tune`                                                                                                                                                                              | Experiment tracking                                                                                                                                                                                                                                                                                                                     |
| Extras              | `zukunft[gbm]`, `zukunft[torch]`, `zukunft[tune]`, `zukunft[plots]`, `zukunft[holidays]`, and one per pretrained family                                                                                                     | The core wheel contains the compiled kernels and depends on Polars, NumPy and SciPy only                                                                                                                                                                                                                                                |

## Implementation architecture

The implementation is six thin layers over Polars. Every layer above the kernels is Python that builds lazy plans, and each depends only on the layers below it.

*Diagram: Six layers over Polars; only the kernels are compiled (implementation layers · six layers over Polars)*

Only the bottom layer is compiled. Everything above it builds lazy plans, so a new feature, stage or strategy is a few lines of Python.

### One code path

`forecast` is the only function that runs models. `fit` and `predict` are its two halves, and `backtest` maps it over cutoffs. The sketch below is its whole shape; `panel` is already `as_of` its cutoff.

```python
def forecast(fc, panel, h, quantiles):
    bound = bind(fc, panel, h, quantiles)  # schema checks; no data read
    hist = preprocess(fc.preprocessing, panel)  # lazy; state frames collected once
    frames = []
    for name, model in bound.leaves():  # statistical, tabular, neural, pretrained
        scaled, state = fit_transforms(model.transforms, hist)
        fitted = model.fit(scaled, h, quantiles)  # a kernel plan, an estimator or a trainer
        pred = fitted.predict(scaled.extend(h), h, quantiles)
        pred = invert_transforms(model.transforms, pred, state)
        frames.append(pred.with_columns(model=pl.lit(name)))
    pred = pl.concat(frames)
    pred = combine(bound.combined(), pred)  # ensembles and stacks, on the original scale
    pred = bound.uncertainty.apply(pred)  # conformal joins scores from an inner backtest
    return apply_adjustments(fc.adjustments, pred)  # clip, round, reconcile
```

- **Bind is `collect_schema()`.** The forecaster builds each model’s lazy plan and resolves its schema. Unknown columns, type errors and name clashes fail there, before any data is read.
- **Inner backtests are recursion, not a second engine.** Conformal, learned ensembles, stacks and `Tuned` call `backtest` on the training panel, which calls `forecast` again.
- **Batches of series.** A fit collects one batch at a time, selected by a hash of the keys, so memory is bounded by the batch and not by the panel.

### What each call compiles to

Every public call is a short Polars plan, which is what keeps the layers thin.

| Call                           | Polars plan                                                                         |
| ------------------------------ | ----------------------------------------------------------------------------------- |
| `panel.as_of(c)`               | One `with_columns` of `pl.when(time <= limit).then(column)` per time-varying column |
| `zk.preprocessing.fill_gaps()` | A grid of keys and time steps, left-joined to the frame                             |
| `zk.lag(c, k)` at clamp s      | `pl.col(c).shift(max(k, s)).over(keys, order_by=time)`                              |
| A feature                      | `expr.over(keys, order_by=time)`                                                    |
| `zk.across(expr, by)`          | `expr.over(time, *by)`                                                              |
| `zk.window(expr, n)`           | `rolling(index_column, period, group_by=keys).agg(expr)`, joined back               |
| `zk.history(expr)`             | `group_by(keys).agg(expr)` on rows up to the cutoff, joined back                    |
| Transform state                | `group_by(by).agg(state)`, collected once into `fitted.state`                       |
| Transform apply and invert     | A join on `by`, then `with_columns`                                                 |
| Statistical fit                | `group_by(keys).agg(kernel.fit(y, X))`: the state frame                             |
| Statistical predict            | `state.select(keys, kernel.predict(state, h))`, exploded to rows                    |
| Direct training frame, step s  | The feature frame at clamp s, filtered to rows with a target                        |
| Conformal                      | An inner `backtest`, then `group_by(model, step).agg(quantile)`, joined to `pred`   |
| Ensemble weights               | An inner `backtest`, `evaluate`, a normalisation, then a join and a weighted sum    |
| `bottom_up` reconciliation     | One `group_by(level keys).agg(sum)` per level                                       |
| `ols`, `wls_*`, `mint_shrink`  | NumPy linear algebra on a pivot of one model and cutoff                             |
| `zk.evaluate`                  | A join of `scale`, then `group_by(by).agg(metric expressions)`                      |

### The one eager loop

Recursion cannot be a single plan, because step s reads the prediction of step s − 1. The loop holds the last `lookback` rows of every series as one `DataFrame`.

Each step appends a row per series, evaluates the features on the tail, predicts, and writes the prediction into the target. The loop runs h times over all series together, so its cost is h feature passes over `lookback` rows per series.

### State and persistence

- **A `Fitted` is three things:** the spec, a dict of state frames, and one payload per tabular, neural or pretrained model.
- **`fitted.save(path)`** writes `state/*.parquet`, `models/{name}/` in each library’s own format, `spec.bin` and `versions.json`.
- **The spec is version-bound.** It holds Polars expressions, and Polars documents that serialized expressions are not stable across its versions ([`Expr.meta.serialize`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.meta.serialize.html)). `zk.load` checks the stamp and names the version to install. State frames and model files stay readable either way.

### Polars 2 behaviour the design relies on

- **Streaming is the default engine.** `collect` on a lazy query runs the streaming engine, which does not keep row order through joins, group-bys and unpivots ([upgrade guide](https://docs.pola.rs/releases/upgrade/2/)). The library therefore passes `order_by=` to every window, asks for `maintain_order` where a later step needs it, and sorts results once at the end.
- **Spill to disk.** Sorts and window functions can spill, and joins since 2.2; group-bys cannot yet ([release post](https://pola.rs/posts/release-polars-2/)). Batching by series covers the group-by that fits statistical models.
- **Selectors are strict.** `pl.col` is no longer coerced to a selector in set operations ([upgrade guide](https://docs.pola.rs/releases/upgrade/2/)). Role names combine with selectors through `cs.by_name(*panel.known)`.
- **Plugins run without the GIL.** An expression plugin is compiled Rust that Polars links at run time and calls from its own threads ([expression plugins](https://docs.pola.rs/user-guide/plugins/expr_plugins/)).

## Feasibility and build order

Nothing in the design needs a capability Polars lacks. The cost sits in the model catalogue, not in the API: the frame layers are weeks of work, and the 29 statistical kernels and 36 networks are the bulk.

Effort is an estimate for one engineer: S is days, M is one to three weeks, L is one to three months, XL is more than three months.

| Component                                         | How it is built                                                                                               | Effort | Main risk or limit                                                                                    |
| ------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- | ------ | ----------------------------------------------------------------------------------------------------- |
| Panel, `as_of`, `validate`, `profile`, `extend`   | Polars expressions over the frame                                                                             | S      | Calendar frequencies such as `1mo` need a per-series row index to count steps                         |
| Lag columns, feature evaluation, the three scopes | `shift`, `over`, `rolling`, `group_by`                                                                        | M      | A feature that carries its own `.over()`, which the per-series context forbids and bind has to detect |
| Preprocessing and transforms                      | Expression triples; the frame protocol for `diff`, `detrend`, `deseasonalize`                                 | M      | Box-Cox lambda and the `auto_diff` tests need kernels                                                 |
| Tabular strategies and four estimator adapters    | Training frames from the feature primitive; adapters for categoricals, early stopping and quantile objectives | M      | Upstream estimator APIs change                                                                        |
| Recursive loop                                    | An eager loop on the `lookback` tail                                                                          | M      | h feature passes; cost grows with `lookback` times the number of series                               |
| Statistical kernels, 29 models                    | Rust ports of published algorithms: fit, predict, simulate and update per model                               | XL     | The largest numerical work, above all the automatic ARIMA, ETS and TBATS searches                     |
| `zk.ts` calculators                               | Expression compositions; kernels for the entropy, complexity and spectral calculators                         | L      | Each output has to match tsfresh                                                                      |
| Neural trainer                                    | A Lightning module and data module: window sampler, losses, scalers, early stopping, checkpoints              | L      | Reproducibility across devices                                                                        |
| Neural architectures, 36                          | One network module each on the shared trainer                                                                 | XL     | Volume; each needs a reference result to test against                                                 |
| Pretrained adapters, 8                            | Thin wrappers over each model’s own package                                                                   | M      | Upstream packages change often and conflict on dependencies                                           |
| Conformal, bootstrap, ensembles, stacks           | An inner backtest, then joins and group-bys                                                                   | M      | Nested folds multiply fits; `zk.explain` shows the count                                              |
| Sample paths                                      | Kernel simulation; resampled error paths; recursive feedback                                                  | L      | Recursive paths cost n times h estimator calls; joint paths need every series in one pass             |
| Backtest, metrics, `evaluate`, `select`           | `forecast` over `as_of`; expressions                                                                          | S      | Memory when many folds are kept; `sink=` covers it                                                    |
| Tuning                                            | An Optuna objective over `backtest`                                                                           | S      | Trial time, not code                                                                                  |
| Hierarchies                                       | `aggregate` by grouping sets; reconciliation in NumPy                                                         | M      | `mint_shrink` covariance: 10,000 series need 0.8 GB as float64                                        |
| Scenarios                                         | `predict(data=edited)` per scenario                                                                           | S      | Edits outside the training range; `check` reports them                                                |
| Save and load                                     | Parquet, per-library model files, the serialized spec                                                         | M      | The spec is bound to the Polars version                                                               |
| Plots, 18                                         | Altair charts over the standard frames                                                                        | M      | Chart size on large panels; `n=` samples series                                                       |
| Datasets                                          | Download, checksum, cache as Parquet                                                                          | M      | Publisher URLs move                                                                                   |

### Build order

Each phase ships a complete surface. Later phases add entries to `zk.models` and never change a signature.

1. **Frames and tabular models.** Panel, `as_of`, features, preprocessing, transforms, `Recursive`, `Direct`, `MultiOutput`, the adapters, backtest and metrics. The library is useful with gradient boosting from here.
2. **Statistical tier 1 and uncertainty.** Kernels for the baselines, exponential smoothing, ETS, ARIMA, Theta and the Croston family; then conformal, bootstrap, ensembles and tuning.
3. **Decisions around forecasts.** Hierarchies, scenarios, sample paths, plots, datasets, save and load.
4. **Neural and pretrained.** The trainer with a first set of networks (`MLP`, `NBEATS`, `NHITS`, `TiDE`, `DeepAR`, `TFT`, `PatchTST`), then the eight adapters.
5. **The long tail.** The remaining statistical models, the remaining networks and the full `zk.ts` set.

## Models and methods to implement

This is the implementation list: every model class, feature method, transform and core method zukunft ships. The sections above define the names.

### Statistical models

29 classes in `zk.models`, each a Rust kernel. A variant is a `method=` or an unset parameter, not a class. Every model takes `season=` and `transforms=`, and those with regressors take `known=`. Tier 1 is built first.

| Family                 | `zk.models`                                                                                                               | Tier |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------- | ---- |
| Baselines              | `HistoricAverage`, `Naive`, `RandomWalkWithDrift`, `SeasonalNaive`, `WindowAverage`, `SeasonalWindowAverage`              | 1    |
| Exponential smoothing  | `SimpleExponentialSmoothing`, `SeasonalExponentialSmoothing`, `Holt`, `HoltWinters`; `alpha=None` estimates the parameter | 1    |
| Automatic selection    | `AutoARIMA`, `AutoETS`, `AutoTheta`                                                                                       | 1    |
| Automatic selection    | `AutoCES`, `AutoMFLES`, `AutoTBATS`                                                                                       | 2    |
| ARIMA                  | `ARIMA`, `AutoRegressive`                                                                                                 | 1    |
| Theta                  | `Theta(method=)` with `"standard"`, `"optimized"`, `"dynamic"` or `"dynamic_optimized"`                                   | 1    |
| Intermittent demand    | `Croston(method=)` with `"classic"`, `"optimized"` or `"sba"`; `ADIDA`, `IMAPA`, `TSB`                                    | 1    |
| Multiple seasonalities | `MSTL`, `MFLES`, `TBATS`; `season=` takes a list                                                                          | 2    |
| Volatility             | `ARCH`, `GARCH`                                                                                                           | 2    |
| Utility                | `Constant(value)`; the value can be zero or null                                                                          | 1    |

### Neural models

36 classes in `zk.models`, each implemented in zukunft on PyTorch and Lightning and trained by the shared trainer. A multivariate model forecasts all series of the panel together, so it cannot predict a series it was not fitted on. `TimeLLM` loads its language model from a hub checkpoint.

The networks are built in three groups. First come `MLP`, `NBEATS`, `NHITS`, `TiDE`, `DeepAR`, `TFT` and `PatchTST`. The rest follow by how often published benchmarks use them, and `TimeLLM`, `HINT` and `StemGNN` come last.

| Family      | `zk.models`                                                                             | Series                                                   |
| ----------- | --------------------------------------------------------------------------------------- | -------------------------------------------------------- |
| MLP         | `MLP`, `NBEATS`, `NBEATSx`, `NHITS`, `NLinear`, `TiDE`, `DeepNPTS`                      | Univariate                                               |
| MLP         | `MLPMultivariate`, `SOFTS`, `SOFTSSharp`, `TimeMixer`, `TSMixer`, `TSMixerx`, `XLinear` | Multivariate                                             |
| RNN         | `RNN`, `LSTM`, `GRU`, `DilatedRNN`, `DeepAR`, `xLSTM`                                   | Univariate                                               |
| CNN         | `TCN`, `BiTCN`, `TimesNet`                                                              | Univariate                                               |
| Transformer | `TFT`, `VanillaTransformer`, `Informer`, `Autoformer`, `FEDformer`, `PatchTST`          | Univariate                                               |
| Transformer | `iTransformer`, `TimeXer`                                                               | Multivariate                                             |
| KAN         | `KAN`, `RMoK`                                                                           | Univariate, multivariate                                 |
| GNN         | `StemGNN`                                                                               | Multivariate                                             |
| LLM         | `TimeLLM`                                                                               | Univariate                                               |
| Wrapper     | `HINT`                                                                                  | Any architecture, with a mixture loss and reconciliation |

Every neural model takes the same options:

| Option                                          | Values                                                                                                          |
| ----------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `context=`                                      | The length of the input window                                                                                  |
| `loss=`, point                                  | `"mae"`, `"mse"`, `"rmse"`, `"mape"`, `"smape"`, `"mase"`, `"huber"`, `"tukey"`                                 |
| `loss=`, quantile                               | `"quantile"`, `"huber_quantile"`, `"implicit_quantile"`, `"huber_implicit_quantile"`, `"isqf"`                  |
| `loss=`, distribution                           | `"normal"`, `"student_t"`, `"poisson"`, `"negative_binomial"`, `"tweedie"`, `"gmm"`, `"pmm"`, `"nbmm"`          |
| `scaler=`                                       | `"standard"`, `"robust"`, `"minmax"`, `"minmax1"`, `"invariant"`, `"revin"` or `None`; scales each input window |
| `max_updates=`, `batch_size=`, `learning_rate=` | Training length in gradient updates, windows per update, and step size of the optimiser                         |
| `early_stopping=`                               | `zk.splits.holdout(h=...)`                                                                                      |
| `seed=`, `device=`                              | Seed for sampling and initial weights; `"auto"`, `"cpu"` or a GPU                                               |
| `transforms=`                                   | Target transforms, as on every model                                                                            |
| Architecture hyperparameters                    | Named arguments of each class; an unknown argument raises                                                       |

- **Quantiles.** `"quantile"` trains the quantiles given to `fit`, whether one or several.
- **Scaling per series** is a transform, not a model option: `zk.transforms.scale(method, by=panel.keys)`, with `on=panel.static` for static columns.
- **Default search spaces.** `zk.spaces` has one function per architecture except `TimeLLM`, such as `zk.spaces.nhits(trial)`. Each returns a model for `build(trial)`.

### Tabular models and feature methods

Three strategies wrap any regressor: `Recursive(est)`, `Direct(est)` and `MultiOutput(est)`. `Direct(est, steps=[...])` trains only the listed steps, and `Direct(est, block="all")` with no lag features is a plain regression on covariates.

| Method                          | Spelling                                                                                                                                                                             |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Lags                            | `zk.lags("sales", 1, 7)`, `zk.lag(name, k)`                                                                                                                                          |
| Rolling statistics              | Polars `rolling_*` after a lag, such as `zk.lag("sales", 1).rolling_mean(28)`                                                                                                        |
| Seasonal rolling statistics     | A horizontal reduction over seasonal lags, such as `pl.mean_horizontal(zk.lags("sales", 7, 14, 21, 28))`                                                                             |
| Expanding statistics            | Polars `cum_*` after a lag; `zk.window(expr, n=None)` for the rest                                                                                                                   |
| Exponentially weighted mean     | `zk.lag("sales", 1).ewm_mean(alpha=...)`                                                                                                                                             |
| Offsets and combinations        | A larger lag; arithmetic between expressions                                                                                                                                         |
| Statistics across series        | `zk.across(expr, by=None)` over all series, or `by=` static or known columns. A later feature can read the result by name                                                            |
| Calendar features               | `pl.col(time).dt.*`; cast to a categorical dtype for indicator columns                                                                                                               |
| Fourier terms and holidays      | `zk.fourier(time, season, order)`, `zk.holidays(time, country)`                                                                                                                      |
| Feature names                   | `.alias()`                                                                                                                                                                           |
| Differences                     | `zk.transforms.diff(k)`; `zk.transforms.auto_diff(max_diffs=, season=)` chooses the number, and `season="auto"` finds the period                                                     |
| Scaling per series              | `zk.transforms.scale(method, by=panel.keys)` with `"standard"`, `"minmax"`, `"robust"`, `"robust_mad"` or `"mean_abs"`                                                               |
| Box-Cox                         | `zk.transforms.boxcox(by=panel.keys)`                                                                                                                                                |
| Transforms fitted on all series | A transform with `by=None`, `zk.transforms.custom`, or the `Transform` protocol                                                                                                      |
| Estimator options               | `features=`, `transforms=`, `by=`, `history=`, `exclude=`, `dropna=`, `weight=`, `early_stopping=`, `monotone=`, `fit_kwargs=`, `dtype=`; `lookback=` and `observed=` on `Recursive` |
| Training frame                  | `panel.featurize(features, step=)`, `fc.training_frame(panel, model)`, `fc.inputs(panel)`                                                                                            |
| Conformal intervals             | `zk.uncertainty.conformal(cv=, method=)` with `"distribution"` or `"error"`; `transfer=` for new series                                                                              |
| Default search spaces           | `zk.spaces.lightgbm`, `xgboost`, `catboost`, `linear_regression`, `ridge`, `lasso`, `elastic_net`, `random_forest`                                                                   |

### Pretrained models

8 classes in `zk.models`, one per model family. The first argument is the checkpoint, and every class takes `context=` and `revision=`.

| `zk.models` | Model                      | Runs                  |
| ----------- | -------------------------- | --------------------- |
| `Chronos`   | Chronos, from Amazon       | Locally               |
| `TimesFM`   | TimesFM, from Google       | Locally               |
| `Moirai`    | Moirai, from Salesforce    | Locally               |
| `TiRex`     | TiRex, from NXAI           | Locally               |
| `Toto`      | Toto, from Datadog         | Locally               |
| `TTM`       | Tiny Time Mixers, from IBM | Locally               |
| `FlowState` | FlowState, from IBM        | Locally               |
| `TimeGPT`   | TimeGPT, from Nixtla       | On the Nixtla service |

### Combined models

`Ensemble`, `Stack`, `Bag`, `Residual` and `Hurdle` combine other models, whatever their transforms and features.

### Core methods

| Capability                      | zukunft                                                                                                 |
| ------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Fit and predict                 | `fc.fit`, `fitted.predict`                                                                              |
| Forecast without keeping models | `fc.forecast`                                                                                           |
| In-sample values                | `fitted.insample()`; `zk.backtest(..., insample=True)` for each fold                                    |
| Cross-validation                | `zk.backtest` with `zk.splits.expanding` or `sliding`, `stride=`, `history=`, `refit=`                  |
| Hold-out                        | `panel.as_of(cutoff)`, `zk.with_actual`                                                                 |
| Prediction intervals            | `quantiles=` with `zk.interval`; `zk.uncertainty.conformal`                                             |
| Sample paths                    | `fitted.sample(errors=)` with `"bootstrap"`, `"normal"`, `"t"`, `"laplace"`, `"skew_normal"` or `"ged"` |
| New data without a refit        | `fitted.predict(data=)`                                                                                 |
| Future covariates               | The `known` and `static` roles, `lead=`, `panel.extend(h)`, `fitted.missing()`                          |
| A subset of series              | `where=`                                                                                                |
| Fallback model                  | `fallback=`                                                                                             |
| Interpretable components        | `fitted.components()`                                                                                   |
| Cost before running             | `zk.explain`                                                                                            |
| Tuning                          | `zk.tune`, `zk.Tuned`, `zk.spaces`                                                                      |
| Save and load                   | `fitted.save`, `zk.load`                                                                                |
| Plot                            | `zk.plots.forecast`                                                                                     |

## Polars recipes and limits

Seven common needs have no zukunft function, because Polars meets each in one line. The API also states five limits.

### What Polars already does

| Need                                  | Polars                                                                                                  |
| ------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| Apply a frame function to a panel     | `panel.replace(frame=fn(panel.frame))`                                                                  |
| Resample to a coarser frequency       | `group_by_dynamic(time, every=freq, group_by=keys).agg(...)`, then `panel.replace(frame=..., freq=...)` |
| Calendar parts                        | `pl.col(time).dt.weekday()` and the rest of `.dt`                                                       |
| Series identity as one column         | `pl.concat_str(panel.keys, separator="/").cast(pl.Categorical)`                                         |
| Steps since the series began          | `pl.int_range(pl.len())`, as a feature                                                                  |
| A train and test split                | `panel.as_of(cutoff)` and a `filter`                                                                    |
| Several forecasters in one comparison | `pl.concat` of their backtests                                                                          |

### Limits

- **`mint_shrink` is quadratic in memory.** It holds a covariance of every series in the hierarchy. `wls_var` and `bottom_up` have no such limit.
- **Recursive sample paths are expensive.** They cost n times h estimator calls. Large panels use `where=`, a direct model, or `conformal` paths.
- **Multivariate networks fix their series at fit.** `predict(data=...)` with a new series raises for them.
- **A saved forecaster is bound to its Polars version.** State frames and model files stay readable; the spec may need a refit after an upgrade.
- **`where=` saves no work under cross-series stages.** `zk.across`, reconciliation and joint paths compute every series first.

### Sources

- [Polars 2.0 upgrade guide](https://docs.pola.rs/releases/upgrade/2/): streaming as the default engine, row order, selector and cast strictness.
- [Release of Polars 2.0](https://pola.rs/posts/release-polars-2/): spill to disk, `collect_schema()` for early schema errors.
- [`Expr.meta.serialize`](https://docs.pola.rs/api/python/stable/reference/expressions/api/polars.Expr.meta.serialize.html): serialized expressions are not stable across Polars versions.
- [Expression plugins](https://docs.pola.rs/user-guide/plugins/expr_plugins/): compiled expressions, registered at run time.
