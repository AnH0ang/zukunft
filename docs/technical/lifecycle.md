# Batch execution and the fitted object

The main memory costs depend on the training algorithm, the number
of series that interact, and how many results you retain. A Parquet
sink can keep the caller from holding every forecast at once. The fit
can still need a full feature matrix or a set of aligned histories.

## When computation runs

| Call | Execution boundary |
| --- | --- |
| `Panel`, `as_of`, `extend`, `featurize` | Build lazy queries and resolve the schema. The original source can remain a Parquet scan. |
| `validate`, `profile`, `Split.cutoffs` | Execute reductions and return a small eager frame. |
| `fc.training_frame` | Return a lazy model input query. A preprocessing stage such as a model-based detector can run its own validation work. |
| `fit` | Validate data, collect transform parameters, train models, and run any nested validation. The result retains state and references to its input plans. |
| `predict`, `sample`, `forecast`, `backtest` | Execute the requested work before returning. Without a sink the result is a `DataFrame`. With a sink the result scans completed files. |
| `evaluate`, `select`, `weights`, `combine` | Follow the input frame type. A lazy input allows further filtering and aggregation before collection. |

A fit can retain a lazy reference to a source file. Keep the source
available and unchanged if later calls need that plan. A saved fit
includes snapshots of those lazy inputs.

## What a batch contains

`ZUKUNFT_BATCH_SIZE` sets a positive number of complete series. The
default is 4096. Keys stay together even when their history lengths
differ. A batch of 20 long series can need more memory than a batch
of 100 short ones.

| Operation | Unit of work and retained data |
| --- | --- |
| Basic statistical kernels | Polars groups time-ordered target lists by key. Eligible untransformed models pass chunks of these groups to a Rust batch kernel. The engine retains the resulting state rows. |
| Other local fits | The engine collects sorted distinct keys, restricts the panel to each key batch, and combines the fitted state frames. |
| Custom global fits | A single `fit` call receives an iterator of `Batch` objects. The implementation decides what to keep. |
| Tabular fits | Each estimator trains on a collected feature matrix. Direct models can share an ordered grid across step blocks. |
| Network fits | Windows come from prepared arrays. The network's `series_batch_size` and `batch_size` control training separately. |
| Backtests | Each fold produces a complete forecast with actuals. The sink writes a fold before the next one runs. |
| Scenario calls | The engine concatenates the selected scenarios before writing the result. |

A batch size limits the key slices used by these operations. It does
not limit the size of Polars grouping tables, estimator state, covariance
matrices, or a single series. See [Rust execution](kernels.md) and
[estimator and network training](learning.md).

## When a filter saves work

`where=` accepts predicates over keys and static columns. The engine
selects distinct matching keys and keeps their complete histories.

- `fc.forecast` can restrict the training panel before fitting when
  all models are local, uncertainty is native, and the panel has a
  fixed or per-series cutoff. This shortcut excludes preprocessing,
  transforms, named combinations, adjustments, and cross-series work.
  Otherwise, the full training population determines the fit.
- `fit.predict` can restrict the prediction panel before running the
  models when the specification has no `across` feature, reconciliation,
  or multivariate model. The output filter still enforces the requested
  keys.
- `fit.sample` applies the selection to generated output. Joint draws
  can require residual dates from the other series.

With a prediction sink, independent requests larger than one batch
run predictions on successive key slices. Bootstrap quantiles take
the simulation path instead. A cross-series feature or reconciliation
requires the participating series together. In those cases the engine
can split the output files after computing the full result.

Sampling first computes the point grid. It can partition the remaining
simulation work for conformal fits and for groups of statistical,
direct, and multi-output models without cross-series dependencies.
It shares the joint random draws across those batches. Recursive
feedback can require the complete panel at each step. An eager sample
can have approximately `series × models × horizon × draws` rows.

## Writing forecast results to a sink

Each sink call generates a unique file prefix and sequential part
numbers. It writes Parquet parts on whole-series boundaries and returns
`pl.scan_parquet` over exactly those files. If a later batch fails,
the writer removes the files from the failed call. Previous scans
remain valid while their files exist. A directory wildcard can mix
several separate runs.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl
import zukunft as zk

data = zk.datasets.synthetic(n_series=4, length=30, h=3, freq="1i")
fc = zk.Forecaster({"last": zk.models.Naive()})
fit = fc.fit(data.train, h=3)
with TemporaryDirectory() as root:
    output = Path(root) / "predictions"
    all_rows = fit.predict(sink=output)
    key = data.train.frame.select("id").first().collect().item()
    first = fit.predict(where=pl.col("id") == key, sink=output)
    assert isinstance(all_rows, pl.LazyFrame)
    assert all_rows.select(pl.len()).collect().item() == 12
    assert first.select(pl.len()).collect().item() == 3
```

Forecast output normally sorts by keys, model, cutoff, time, and
any fold, sample, and scenario identifiers. Backtest sinks add a
final lazy sort across the fold files. Keep the sink directory until
all consumers have finished collecting their queries.

## What a fit retains

`fit.spec` holds the requested procedure. `fit.panel` holds the supplied
panel. The engine separately retains the prepared history and model
payloads. One model name can have several fitted payloads when the
forecaster isolates failing keys or substitutes a fallback.

| Inspection | Interpretation |
| --- | --- |
| `fit.report()` | The model that ran for each key, its status and reason, checkpoint details when available, and any unseen-category diagnostics supplied by the estimator |
| `fit.state[name]` | A model's tabular state or a learned ensemble weight frame, when present |
| `fit.state["name.stage"]` | A fitted transform's parameter frame. Direct path sampling also caches its validation errors under `"name.paths"`. |
| `fit.state["multiplier"]`, `fit.state["conformal"]` | The fitted procedure's adjustment factors and validation scores |
| `fit.insample()` | One-step predictions from models that expose them. Their cutoff is one step before each observation. The engine joins actuals from the supplied panel. |
| `fit.residuals()` | The same rows with `residual = actual - pred` |
| `fit.importance()` | Per-step importances for fitted estimators that expose them |
| `fit.components()` | A separate model request for trend, seasonal, and covariate contributions. Unsupported models raise an error. |

The `state` dictionary contains data frames. Trained estimators,
network modules, and a stack's meta-estimator can live elsewhere in
the fitted object. Saving only `state` loses that information. In-sample
diagnostics use the underlying models before named combination and
final adjustments. Use [backtesting](validation.md) to evaluate the
whole procedure.

## Saving and restoring

Only load a directory you trust. The specification and general Python
objects use pickle, which can run code when loaded. Version checks
cannot authenticate a saved fit. A directory can also contain the
original training data, so protect it as you would the input panel.

```python
from tempfile import TemporaryDirectory

from polars.testing import assert_frame_equal
import zukunft as zk

data = zk.datasets.air_passengers()
fit = zk.Forecaster({"year": zk.models.SeasonalNaive(season=12)}).fit(data.train, h=12)
with TemporaryDirectory() as path:
    fit.save(path)
    restored = zk.load(path)
    assert_frame_equal(restored.predict(), fit.predict())
```

`save` materializes the files in a temporary directory inside the
destination. It then replaces the data, state, and model files before
replacing the specification and version stamp. This allows a loaded
fit to save back to its own directory after reading the previous scans.
The replacements occur file by file. Use a fresh directory per version
if other processes can read the fit during a save.

New saves use format 2. When `zk.load` opens an older directory without a
format number, it converts the stored settings into the corresponding
model and stage classes in memory. Loading leaves the original files
unchanged. Saving the restored fit writes the current format.

| File or directory | Data and restoration behavior |
| --- | --- |
| `versions.json` | Storage format, Python, zukunft, Polars, NumPy, SciPy, and selected model libraries already imported at save time. Loading checks for exact zukunft and Polars versions. Other entries aid diagnosis. |
| `spec.bin` | The serialized fitted object, including its specification and references to separate payloads. |
| `state/` | Parquet files for the state dictionary. Loading reads these into memory. |
| `data/` | Parquet snapshots of lazy inputs. Loading opens scans, so these files must remain available. |
| `models/` | Additional payload files, including Python objects and native model data when supported. |

LightGBM boosters use text, XGBoost boosters use UBJ, and fitted
CatBoost regressors and classifiers use CBM. A fitted zukunft network
stores its PyTorch state dictionary separately. Loading reconstructs
the module, loads weights onto the CPU, and selects evaluation mode.
A pretrained adapter can still require the original checkpoint.
Preserve the model dependencies and checkpoint revisions with any
deployment. A scan of forecast files alone cannot generate a new
horizon.

## Extending the execution path

A custom `LocalModel` returns one dictionary of state per series.
Dictionary keys must not collide with panel keys. Prediction returns
exactly `h` rows with `pred` and any requested quantile columns.
A custom `GlobalModel` receives training batches and returns a single
payload. Its prediction method receives a `Batch` with history and
future rows and returns keys and timestamps alongside predictions.

Declare the supported roles, quantiles, and horizon requirements in
`Capabilities`. `Batch.windows(context, h)` sorts by keys and time,
creates overlapping target windows within each series, and skips
series shorter than `context + h`. The two arrays contain the context
and forecast portions of each window.

`zk.testing.check_model` compares the output grid and repeated
predictions. `check_leakage` compares non-history feature columns with
and without the cutoff mask for each requested step. The
[custom model guide](../how-to/model.ipynb) and
[save and load examples](../how-to/persistence.ipynb) exercise these
interfaces.
