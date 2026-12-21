# Contributing to zukunft

Use Python 3.13 or later, Rust from `rust-toolchain.toml`, uv and just.
Run `just setup` from the repository root. For local work on the optional
families use `uv sync --python 3.13 --locked --extra gbm --extra jax --extra tune --extra plots --extra holidays --group docs`.
Run `just build` after editing Rust. The extension and the installed Polars
runtime must use compatible plugin interfaces.

Run `just format` before `just check`. Add type annotations, a short NumPy
docstring and a runnable example to public objects, export them through
`__all__`, and link to a guide or tutorial. mkdocstrings uses these exports
to build each module's API reference. Keep notebooks free of output.
Run `just docs` to test docstrings and Python examples, execute notebooks
and build the site. Run `just coverage` to see uncovered Python lines.

For pull requests to `main`, **Tests** runs `just test` and an isolated
package smoke test on Linux with Python 3.13 and the locked core and
development dependencies. It then installs the `jax` extra and runs the
neural tests on CPU. Tests for missing extras skip automatically.
When changing an optional integration, add its extra locally with
`uv sync --locked --extra <name>` and run `just test` again.

## Source layout

The package root in `src/zukunft/` exposes the main forecasting concepts.
Keep supporting code with the operation it serves.

| Package | Where to start |
| --- | --- |
| `base/` | `contracts.py` defines model interfaces. `batches.py` reads complete series, `expressions.py` builds Polars expressions and `frames.py` handles forecast columns and output. |
| `forecaster/` | `procedure.py` defines `Forecaster` and `fitted.py` defines `Fitted`. Follow `engine.py` for model execution, `planning.py` for validation plans and `persistence.py` for saved fits. |
| `datasets/` | Loaders are grouped by dataset family. `sources.py` lists the archives and checksums, `archives.py` manages the cache and `bundle.py` builds the train and test splits. |

Each public forecasting model has a module under `src/zukunft/models/`.
For example, `statistical/auto_arima.py` defines `AutoARIMA`. Both
`zukunft.models.AutoARIMA` and `zukunft.models.statistical.AutoARIMA`
refer to that class. When adding a model, import it and include its name in
`__all__` in both the family and model package initializers. Describe its
inputs and interval support in the [model catalogue](docs/reference/models.md)
and add an example to the family's notebook.

| Family | What belongs in the model module | Shared code |
| --- | --- | --- |
| `statistical/` | Parameters, validation and kernel settings | `base.py` binds periods and builds Polars expressions. In `crates/zukunft-core/src/`, `model.rs` selects the family for fitting, prediction and simulation. Keep the corresponding numerical routines together in the family module. |
| `tabular/` | Strategy-specific training rules and prediction | `Tabular.fit` in `base.py` trains groups and `fitted.py` stores fitted state. Register each estimator adapter in `estimators.py` and keep its options, early stopping and refit rules together, as in `lightgbm.py`. |
| `neural/` | Architecture settings, network construction and the optional tuning function exported by `zukunft.spaces` | `windows.py` prepares inputs. `module.py` defines the Flax forecasting module, `training.py` runs the Optax updates and `distributions.py` converts distribution outputs. |
| `pretrained/` | Checkpoint loading, input capabilities and inference | `base.py` manages context and fitted state. `outputs.py` converts predictions and interpolates quantiles. |
| `combined/` | Member selection, model-specific fitting and aggregation | `base.py` defines how named and nested models work with `forecaster/engine.py` and `forecaster/procedure.py`. |

Keep each neural architecture in its model file. For example, `neural/nbeats.py`
defines the `NBEATS` specification, its residual blocks and the `nbeats` search
space. Import JAX and Flax and define the network inside `build_network` so
users can configure the model without installing the `jax` extra. Implement
`Network.__call__(x, mask=None, cov=None, *, training=False)`. Use the
`training` flag to disable dropout and other stochastic layers at inference.

The neural reference tests use fixed weights and sampled windows because
JAX and PyTorch draw different random sequences. The file
`tests/reference/data/neural_weights.msgpack` contains the seed 23 CPU
parameters from the original networks at `e9d2483` in Flax layout. Dense
kernels are transposed, attention maps have separate head axes, and LSTM
biases are summed per gate. The tests compare the forward passes with
NeuralForecast and replay five training updates for the models without
dropout. The reference generators still use NeuralForecast's own runtime.

Use `@attrs.frozen` for specifications and `@attrs.define` for mutable fitted
state. Put normalization and validation on fields so `.replace()` applies the
same rules as construction. Use `__attrs_post_init__` for checks that depend
on several settings.

Time-series calculators live in public modules under `src/zukunft/ts/`, grouped
by topic. For example, `zukunft.ts.summary.mean` is also available as
`zukunft.ts.mean`. Export new calculators from `ts/__init__.py` and add them
to the relevant presets in `ts/presets.py`.

For a metric that only needs forecast columns, return an aliased Polars
aggregation with `custom`, as in `metrics/point.py`. For scores that need
extra inputs, implement `BaseDerivedMetric.score` as in `metrics/relative.py`.
Use `@frozen(field_transformer=metric_fields)` to preserve the
constructor argument order and build `metric.expr` after the inputs are set.
The score method supplies the formula for both `metric.expr` and `evaluate`.
Export the factory from `metrics/__init__.py`. Test the standalone expression
and grouped evaluation, including a renamed score.

Keep each reversible transform and its public constructor in the same
module under `transforms/`. The pipeline applies stages in declaration order
and inverts them in reverse order. Test that predictions survive saving
and loading a fitted forecaster.

## Forecasting changes

- Keep roles explicit and sort before any order-sensitive aggregation.
- Always mask through `Panel.as_of`. Test with shuffled history and a changed
  value after the cutoff.
- Use Polars expressions for data movement and Rust for statistical recursions.
  Keep optional libraries out of core imports.
- Add a small regression case for a numerical correction. Reproduce the
  discrepancy before changing the algorithm. Run reference generators in
  the reference dependency group and store the golden values and versions.
  Run `uv run --no-sync python tools/reference/volatility_host.py` before
  the first test run on a platform without a checked-in volatility fixture.
  It runs StatsForecast in an isolated environment with the host's SciPy
  and NumPy versions. For SciPy 1.16 and later on Linux x86-64, use
  the same OpenBLAS kernel for generation and testing. The filename
  records the kernel loaded by SciPy.
- Run `just bench` to try the benchmarks on the current commit. The
  [ASV guide](benchmarks/README.md) covers comparing commits and
  updating the results in the documentation.

## Release verification

Run `just rust-coverage` on macOS or Linux with cargo-llvm-cov 0.9.4 and
the rustup component llvm-tools-preview installed. The script runs both
the Rust unit tests and Python tests against an isolated, instrumented
Polars plugin. It fails below 90% line coverage.

Use `just release-check` with the development, documentation and model
dependencies installed. The Python release threshold is 100% across the
core and extras. When optional runtimes require separate environments,
pass their coverage data files, including the source-only smoke run, as
arguments to `just release-check`. The recipe combines their measurements
with the main test run before checking the threshold.

Run the Wheels and release workflow manually on the candidate revision
with TestPyPI disabled. It builds all seven wheels, checks their ABI tags
and smoke tests the Linux wheels on Python 3.13. Confirm that GitHub Pages
uses the Actions deployment source and that PyPI trusts the
`AnH0ang/zukunft` repository, `release.yml` workflow and `pypi` environment.
For the first publication, register a pending publisher in the PyPI account.
Wait for the applicable CI checks and the dry run of Wheels and release
to pass on that exact commit before pushing the version tag.
Pushing the corresponding `v` tag triggers another wheel build, smoke tests,
publication, the GitHub release and documentation deployment.
