# Contributing to zukunft

Use Rust from `rust-toolchain.toml`, uv and just. Run `just sync` from the
repository root to install all extras and dependency groups from `uv.lock`.
For the core package and development tools, run `uv sync --locked`. Select
individual extras with `uv sync --locked --extra gbm --extra tune`.

Run `just build` for a debug build or `just build-release` for an optimized
build. Both use `maturin develop --uv`. Rebuild after editing Rust or if
the compiled extension is missing. Tests use the installed build directly.

Run `just fmt` to format code, `just check` to lint Python and `just typecheck`
to check types. Run `just verify` for all static checks and `just test` for
Rust and Python tests. Run `just coverage` to see uncovered Python lines.

Give each public object type annotations and a short NumPy-style docstring.
Export it through `__all__` and link to a guide or tutorial. mkdocstrings uses
these exports to build each module's API reference.

## Documentation

Run `just docs` to test the Python examples in the README and Markdown guides,
then build the site. Both `just docs-build` and `just docs-serve` render saved
notebook outputs. The documentation workflow also runs the first forecast,
statistical model, and interval notebooks offline.

Follow the [Google developer documentation style guide](https://developers.google.com/style/highlights).
Give each tutorial a forecasting question, a real dataset, and a result the
reader can check. Explain which observations the model can use and which
ones you reserve for evaluation. Keep how-to guides focused on one task.

After `just sync`, run `just docs-notebooks docs/tutorials/backtesting.ipynb`
to refresh one notebook or `just docs-notebooks` to refresh them all. Both
commands use `jupyter nbconvert --execute --inplace`. Check the saved outputs
for local paths and training logs before committing the updated `.ipynb` files.

## Pull request checks

For pull requests to `main`, **Tests and quickstart** builds one Linux
wheel with Python 3.13 and runs the Rust tests once. Python 3.13, 3.14 and
3.15 each install that wheel with the locked core and test dependencies,
run the README forecast and feature examples, then run the Python suite.
Tests for missing extras skip automatically. Select `quickstart_only` on
a manual run to check just the examples. To run them locally after
`just build`, use
`just docs-test`.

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
inputs and interval support in the [model catalog](docs/reference/models.md)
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
- Run `just benchmark` to time individual zukunft operations or
  `just benchmark-comparisons` to compare libraries. The
  [benchmark guide](tests/benchmarks/README.md) covers the release build,
  adding cases and comparing commits in CodSpeed.

## Releases

[release-please](https://github.com/googleapis/release-please) handles version
bumps, `CHANGELOG.md`, tags and GitHub releases. On each push to `main`, the
**Release** workflow opens or updates a release pull request. Merge that pull
request to publish the version it proposes.

### Commit messages

release-please reads the commits on `main` and ignores any that don't follow
[Conventional Commits](https://www.conventionalcommits.org/). When you squash
a pull request, check that the commit title has a type, such as
`fix(plots): align forecast intervals`.

| Commit | Changelog | Version before 1.0 |
| --- | --- | --- |
| `feat!:`, `fix!:` or a `BREAKING CHANGE:` footer | Listed as breaking | Minor |
| `feat`, `perf`, `fix`, `revert`, `refactor`, `docs` | Listed | Patch |
| `build`, `chore`, `ci`, `test` | Hidden | No release on their own |

Don't edit the version or add changelog entries by hand. To reword an entry
or split a pull request into several entries, add this block to the description of
the merged pull request. The next push to `main` picks it up.

```text
BEGIN_COMMIT_OVERRIDE
feat(models): add VAR and VECM

fix: preserve nanosecond precision in forecast cutoffs
END_COMMIT_OVERRIDE
```

To choose the version yourself, merge a commit with a `Release-As: 1.0.0`
footer. The settings are in
[`release-please-config.json`](release-please-config.json).

### Publish a release

1. On the release pull request, select **Approve workflows to run**. GitHub
   holds these checks because a workflow opened the pull request.
2. To test the distributions, run **Actions → Wheels → Run workflow** on the
   release branch. It builds the source distribution and seven wheels without
   publishing them.
3. Run `just release-check` with the development, documentation and model
   dependencies installed. The Python release threshold is 100% across the
   core and extras. When optional runtimes require separate environments,
   pass their coverage data files to `just release-check`. The recipe combines
   their measurements with the main test run before checking the threshold.
4. Merge the pull request.

The merge creates the `v` tag and a draft GitHub release, builds the
distributions from the tagged commit and uploads them to PyPI. The GitHub
release goes public with the same files once the upload succeeds.

If a job fails, select **Re-run failed jobs** on that run. Don't re-run all
jobs, because release-please won't report the same release twice. If the
code needs a fix, merge the fix and release the next patch version.

### Repository settings

- Under **Settings → Actions → General**, turn on **Allow GitHub Actions to
  create and approve pull requests**.
- PyPI must trust the `AnH0ang/zukunft` repository, the `release.yml` workflow
  and the `pypi` environment.
- GitHub Pages must use the Actions deployment source.
