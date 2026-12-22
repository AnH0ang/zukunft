# Contributing to zukunft

Install CPython 3.13, the Rust toolchain from `rust-toolchain.toml` and just.
The versions are also listed in `mise.toml`. From the repository root,
choose the smallest install that covers your work.

| Command | What it installs |
| --- | --- |
| `just build` | Editable package, debug Rust extension and development tools |
| `just build --extras gbm,tune` | The same environment plus selected model extras |
| `just build --group docs --extras gbm,plots,tune,torch,holidays` | The documentation build and its examples |
| `just sync` | All extras and groups, including the reference libraries |

These commands create `.venv` if needed and install maturin from the
`build` dependency group with pip.
`maturin develop --locked --group dev` builds the extension and installs
the dependencies from `pyproject.toml`. The recipes use `.venv` automatically.
For interactive work, run `source .venv/bin/activate`. Rebuild after editing
Rust, or use `just build-release` for an optimized extension. Installing a
smaller set of extras keeps any previously installed packages.

Manage Python requirements in `pyproject.toml`. Use `project.dependencies`
for runtime packages, `project.optional-dependencies` for extras and
`dependency-groups` for contributor tools. `just sync` picks up new extras
and groups automatically. Fresh installs can select different versions
within the declared ranges. The `--locked` flag checks Rust's `Cargo.lock`.
Run `just upgrade` to update that lockfile and upgrade the installed Python
packages within their allowed ranges.

Run `just fmt` to format code, `just check` to lint Python and `just typecheck`
to check types. Run `just verify` for all static checks and `just test` for
Rust and Python tests. Add type annotations, a short NumPy
docstring and a runnable example to public objects, export them through
`__all__`, and link to a guide or tutorial. mkdocstrings uses these exports
to build each module's API reference. Keep notebooks free of output.
Run `just docs` to test docstrings and Python examples, execute notebooks
and build the site. Run `just coverage` to see uncovered Python lines.

For pull requests to `main`, **Tests** runs `just test` on Linux with
Python 3.13 and the core and development dependencies. Tests for
missing extras skip automatically.

## Source layout

The package root in `zukunft/` exposes the main forecasting concepts.
Keep supporting code with the operation it serves.
Use single-dot imports for siblings, such as `from .kernels import kernel_expr`.
Use absolute imports across packages, such as `from zukunft.panel import Panel`.
Ruff's `TID252` rule rejects imports that start with two or more dots.

| Package | Where to start |
| --- | --- |
| `panel/` | `core.py` defines `Panel`. See `roles.py` for column roles, `frequency.py` for durations, `grid.py` for forecast rows and `validation.py` for checks. |
| `preprocessing/`, `outliers/` | `preprocessing/pipeline.py` applies history corrections. Each correction lives with its constructor. Outlier detectors live in `outliers/`. |
| `models/` | `capabilities.py` selects supported inputs, `contracts.py` defines extension interfaces, `expressions.py` defines expression models and `dispatch.py` identifies fitting interfaces. The old `base/` imports remain available for extensions and saved fits. |
| `forecaster/` | Start at `procedure.py` for `Forecaster` or `fitted.py` for `Fitted`. Follow `planning.py` for dependencies, `training.py` for fallbacks and calibration, `engine.py` for one model and `prediction.py` for output assembly. |
| `uncertainty/` | Find interval strategies in `model_intervals.py`, `conformal_intervals.py` and `bootstrap_intervals.py`. `paths.py` coordinates simulation across models and `sampling.py` draws errors for one model. |
| `hierarchy/`, `scenarios/` | Follow `hierarchy/aggregation.py` from input rows to totals and `hierarchy/reconciliation.py` for forecast adjustments. Scenario edits and comparisons live in `scenarios/edits.py` and `scenarios/comparison.py`. |
| `evaluation/`, `tuning/` | `evaluation/backtesting.py` runs folds and `evaluation/scores.py` scores forecasts. `tuning/objectives.py` defines objectives, `study.py` searches parameters and `routing.py` assigns models to series. |
| `frames/` | `batches.py` reads complete series, `output.py` writes batches and `plugins.py` calls shared numerical kernels. |
| Saved fits | `forecaster/persistence.py` writes and restores the snapshot. `models/serialization.py` handles native estimator formats and neural network weights. |
| `datasets/` | Loaders are grouped by dataset family. `sources.py` lists the archives and checksums, `archives.py` manages the cache and `bundle.py` builds the train and test splits. |

Each public forecasting model has a module under `zukunft/models/`.
For example, `statistical/auto_arima.py` defines `AutoARIMA`. Both
`zukunft.models.AutoARIMA` and `zukunft.models.statistical.AutoARIMA`
refer to that class. When adding a model, import it and include its name in
`__all__` in both the family and model package initializers. Describe its
inputs and interval support in the [model catalogue](docs/reference/models.md)
and add an example to the family's notebook.

| Family | What belongs in the model module | Shared code |
| --- | --- | --- |
| `statistical/` | Parameters, validation and kernel settings | `parameters.py` validates common settings, `kernels.py` builds Polars expressions and `simulation.py` propagates innovations. The Rust entry point is `crates/zukunft-core/src/model.rs`. |
| `tabular/` | Strategy-specific training rules and prediction | `training.py` trains groups and `fitted.py` stores fitted state. Register each estimator adapter in `estimators.py` and keep its options, early stopping and refit rules together, as in `lightgbm.py`. |
| `neural/` | Architecture settings, network construction and the optional tuning function exported by `zukunft.spaces` | `windows.py` prepares inputs. `module.py` implements Lightning training steps and `distributions.py` converts distribution outputs. |
| `pretrained/` | Checkpoint loading, input capabilities and inference | `base.py` manages context and fitted state. `outputs.py` converts predictions and interpolates quantiles. |
| `combined/` | Member selection, model-specific fitting and aggregation | `base.py` defines how named and nested models work with `forecaster/engine.py` and `forecaster/procedure.py`. |

Keep each neural architecture in its model file. For example, `neural/nbeats.py`
defines the `NBEATS` specification, its residual blocks and the `nbeats` search
space. Import PyTorch and define the network inside `build_network` so users can
configure the model without installing PyTorch.

Use `@attrs.frozen` for specifications and `@attrs.define` for mutable fitted
state. Put normalization and validation on fields so `.replace()` applies the
same rules as construction. Use `__attrs_post_init__` for checks that depend
on several settings.

Time-series calculators live in public modules under `zukunft/ts/`, grouped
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
- Reproduce numerical discrepancies before changing the algorithm. Keep
  each test series under 100 points, including the forecast horizon.
  Put expected values directly in the test and name the independent
  implementation and version that produced them. Use tolerances appropriate
  to the quantity being checked. See [reference tests](docs/development/index.md#verification).
- Run `just benchmark` to try the benchmarks in the current environment. The
  [ASV guide](benchmarks/README.md) covers comparing commits and
  updating the results in the documentation.

## Release verification

The `CI` workflow builds distributions on pull requests and pushes to
`main`. It uses the platform jobs from `maturin new`. When changing targets,
edit `tool.maturin.generate-ci.github` in `pyproject.toml`, run
`.venv/bin/maturin generate-ci github` and compare the output with
`.github/workflows/CI.yml`. Keep the stable-ABI checks and the
`workflow_call` trigger so `release.yml` can reuse the same builds.

Run `just publish-dry-run` to build a wheel and source distribution in
`dist/` with maturin's PyPI compatibility checks. This runs locally and
uploads nothing.

Use `just release-check` with the development, documentation and model
dependencies installed. The Python release threshold is 100% across the
core and extras. When optional runtimes require separate environments,
pass their coverage data files to `just release-check`. The recipe combines
their measurements with the main test run before checking the threshold.

Run the Wheels and release workflow manually on the candidate revision
with TestPyPI disabled. It builds the source distribution and all seven
wheels and checks their ABI tags. Confirm that GitHub Pages uses the
Actions deployment source and that PyPI trusts the
`AnH0ang/zukunft` repository, `release.yml` workflow and `pypi` environment.
For the first publication, register a pending publisher in the PyPI account.
Wait for the applicable CI checks and the dry run of Wheels and release
to pass on that exact commit before pushing the version tag.
Pushing the corresponding `v` tag triggers another wheel build,
publication, the GitHub release and documentation deployment.
