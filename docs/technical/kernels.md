# How Polars runs a statistical model

The forecaster gives each statistical model an ordered history for each series.
Polars handles keys and time. A Rust kernel receives numeric values and model
settings. It returns one row of state per series. Forecasting uses that state
and a future grid, so repeated forecasts can reuse the same fitted parameters.

## Follow one series through the bridge

Consider a two-step cycle. With observations `1, 2, 3, 4, 5` the latest
value for the next phase is `4`. The phase after that last occurred at `5`.
The state stores those levels in **forecast order**.

```python
import polars as pl
import zukunft as zk

data = pl.DataFrame({"id": ["A"] * 5, "t": range(1, 6), "y": range(1, 6)})
panel = zk.Panel(data, keys="id", time="t", freq="1i", target="y")
spec = zk.Forecaster({"cycle": zk.models.SeasonalNaive(season=2)})
fitted = spec.fit(panel, h=3)

state = fitted.state["cycle"].row(0, named=True)
assert state["levels"] == [4.0, 5.0]
assert state["fitted"] == [None, None, 1.0, 2.0, 3.0]
assert fitted.predict()["pred"].to_list() == [4.0, 5.0, 4.0]
```

At time 3 the model could use the value at time 1. The first two fitted
values are null because those phases had no predecessor. Replacing the
nulls by zero would introduce two artificial residuals.

```text
history                 one row per key                forecast rows
id  t   y               id  levels   fitted            id  t  step  pred
A   1   1  ─┐           A   [4, 5]   [null, null,      A   6    1     4
A   2   2   │                         1, 2, 3]         A   7    2     5
A   3   3   ├─ fit ───►                    └─ predict ► A   8    3     4
A   4   4   │
A   5   5  ─┘
```

## What crosses the language boundary

| Stage | Implementation | Responsibility |
| --- | --- | --- |
| Bind | `zukunft/forecaster/engine.py`, `FittedModel.train` | Restrict routed keys, resolve model durations against the frequency, fit transforms and select training rows through each cutoff. |
| Build expressions | `Statistical.settings` in `zukunft/models/statistical/base.py` and `kernel_expr` in `zukunft/models/statistical/kernels.py` | Convert periods and options to Polars plugin arguments. The known regressor names determine the order of the input expressions. |
| Convert data | `crates/zukunft-plugin/src/lib.rs`, `export_model!` | Declare output schemas, unpack Polars series, deserialize the Rust `Spec` and convert numeric results to typed Polars fields. |
| Fit or forecast | `crates/zukunft-core/src/model.rs`, `Model` implemented by `Spec` | Validate one numeric series and its regressors, dispatch to the [model family](models.md) and construct a `Fit` or `Forecast`. |
| Restore the grid | `Statistical.predict_frame` and `Fitted.predict_raw` | Align lists of values with sorted future timestamps and add keys, model name, cutoff and step. |

Season lengths, windows and lags reach Rust as counts of observations. For
example, an integer `lags=3` in `AutoRegressive` expands to `[1, 2, 3]`.
A sequence `lags=[1, 3]` leaves out lag 2. `TSB` maps its size and
occurrence rates to separate smoothing parameters. `ARCH` and `GARCH`
use the internal order `[p, 0, q]`.

The bridge holds the native likelihood and recursion for volatility models.
For a new ARCH or GARCH fit it also calls SciPy's constrained optimizer
through PyO3. That call acquires the Python interpreter. Profiles of these
fits can therefore include Python and SciPy time inside a Polars expression.

## Two Polars execution plans

**Grouped expressions** handle iterative models, known regressors, transforms
and updates. Polars casts the target and each selected regressor to
`Float64` and sorts each by time within the same key. `fit_model` returns
one struct per group. For prediction, the bridge joins the state by key,
passes the ordered future regressors to `predict_model` and obtains lists
whose length equals the number of future rows in the group. Polars explodes
time and every result column together.

**Batched expressions** reduce call overhead for small independent recursions.
Without transforms the eligible models are `Constant`, `HistoricAverage`,
`Naive`, `SeasonalNaive`, `RandomWalkWithDrift`, both window averages, both
simple and seasonal exponential smoothing, `Croston` and `TSB`. Polars first
builds an ordered list per key. `fit_batch` iterates over those lists and
returns one struct for each input list. `predict_batch` takes one encoded
state and one horizon per key.

If every series has the same horizon, the key order matches and the request
contains only points, `predict_local` in `forecaster/local.py` can place the exploded predictions
beside the existing grid. A subset, quantile request or component request
can require the general alignment path. The model equations stay the same.

`ZUKUNFT_BATCH_SIZE` defaults to 4,096 series. The grouped plan partitions
by whole keys. The batched plan collects chunks of grouped lists. Lowering
the limit can reduce the size of intermediate batches. The grouping operation,
the longest individual history and the final state tables still require
memory. See [the forecaster execution plan](forecaster.md) for what happens
before the model runs.

## How to interpret state

Use `fitted.state[model_name]` for diagnostics and `fitted.report()` to
check which model actually ran for each key. A fallback can place a different
kind of state under the requested name.

| Field | Interpretation |
| --- | --- |
| `selected` | Algorithm or selected form, such as a fitted ARIMA order. Its meaning varies by family. |
| `sigma` | Residual scale on the model's training scale. The default uses the root mean squared finite fitted error. Some families estimate an innovation scale with a different denominator. |
| `loglik`, `aic` | Optional fit diagnostics. The default Gaussian log likelihood requires a positive residual sum of squares. A family can replace it with its own likelihood. An automatic search may rank candidates by corrected AIC while storing ordinary AIC. |
| `params`, `coefficients` | Model-specific parameters and, for regression models, the slopes for the selected known columns in input order. |
| `levels` | Numeric recursion state. A seasonal baseline stores a cycle. ARIMA uses these slots for orders and, on some paths, integration anchors. |
| `fitted` | In-sample values in time order on the training scale. Use `fitted.insample()` to align them with timestamps and restore the target scale. |
| `__state` | Opaque binary encoding of the Rust `State`. It includes the recursion data and any model-specific payload needed to resume prediction. |

The binary column uses `bincode`. The numeric lists help diagnose the
fit, but changing those lists does not rewrite the encoded recursion.
Use [save and load](lifecycle.md) for a complete fitted procedure, including
the transforms and model specification.

Optimized Croston can defer the expensive prefix fits when training for
points alone. Its state can then contain an empty `fitted` list and the
ordered history in an internal column. Asking for in-sample predictions,
residuals or native quantiles materializes the full fit. Use the resulting
diagnostics when evaluating residual scale.

## Missing values and failures

The core expects a nonempty finite target and one complete equal-length
vector for every regressor. Training and prediction both check regressor
lengths. A missing future price can stop prediction even if the historical
prices were complete.

Grouped input nulls become nonfinite values at the numeric boundary.
When a differencing transform created leading missing observations, the
bridge removes that prefix from the target **and** every regressor, then
pads the fitted values with the same number of nulls. A gap in the middle
of a series still needs a preprocessing policy. The batched path reads
contiguous finite histories. Nonfinite numeric predictions and unavailable
fitted values return as nulls in the Polars lists.

A Rust error becomes a Polars compute error with the statistical kernel
context. The Python wrapper adds the model name and operation. Check
the failure message alongside [the fit report](../reference/schemas.md)
when diagnosing skipped series or substitutions.

## Quantiles, components and simulated paths

The base forecast struct contains parallel lists for `pred`, the internal
scale `__sd`, `seasonal` and `covariates`. The grouped schema adds one
list per requested quantile. A family can return native quantiles directly.
Otherwise the bridge computes `pred + z(q) × __sd` using the standard
normal quantile. The batch wrapper performs the same calculation with
`NormalDist` in Python.

For supported component requests the wrapper defines
`trend = pred − seasonal − covariates`. These terms add up on the **model
scale**. A nonlinear inverse transform need not preserve an additive
decomposition. The trend column can contain the level, drift and other
unassigned effects.

For residual sampling, `zukunft/uncertainty/sampling.py` builds innovations in
training units. The `propagate` expression orders them by sample and time
inside each series. `crates/zukunft-core/src/model.rs` treats each
contiguous block of `h` values as a new path. For example, with seasonal
lag 2, innovations `[1, 2, 3, 4]` become offsets `[1, 2, 4, 6]`. The next
sample starts with a fresh recursion. The caller adds offsets to the point
path and inverts transforms per trajectory. See [prediction](prediction.md)
for how forecasts and uncertainty requests are assembled.

## Other native expressions

The same extension registers `boxcox_lambda`, `ndiffs`, `stl_seasonal`,
`season_length`, `sample_entropy` and `calculate`. These support transform
selection and [time-series calculators](../how-to/calculators.ipynb).
Their inputs and output shapes differ from the forecasting kernels.
For example, `ndiffs` returns a single unsigned integer, while
`stl_seasonal` returns a seasonal value for each input row and requires
two complete cycles.

For `fft_aggregated`, RustFFT computes the spectrum once per reduction.
The weights are the magnitudes of bins from zero through half the input
length, inclusive. The centroid is the weighted mean bin index. Variance,
skewness and kurtosis use distances from this centroid. Kurtosis is the
fourth central moment divided by the squared variance. Both higher moments
are undefined below a variance of 0.5. Welch power estimates use overlapping
windows of up to 256 values, subtract each window's mean, apply a Hann
window and average the resulting power spectra.
