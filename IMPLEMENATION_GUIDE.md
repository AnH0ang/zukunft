# IMPLEMENTATION_GUIDE.md

This guide specifies how to build zukunft as the API design tab describes it. It fixes the repository layout, the toolchain, the Rust and Python architecture, the quality gates, and ten milestones cut into work packages.

Three facts shape it. Every rule here can be checked by a command. The first release contains everything in the design. The mechanics the design depends on were run against Polars 2.2.0 before this guide was written, and the results are under Verified mechanics.

The design tab is the source of truth for the public API. Where this guide and the design disagree, the design wins and the guide is corrected.

## Choices to make first

Eight choices cannot be derived from the design. Each has a default, so the first work package can start without an answer.

| Choice                              | Default if nothing is said                                                                                                                            | Needed by |
| ----------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| Package and repository name         | `zukunft` on PyPI and on GitHub. Neither name has been checked for availability; reserve both before M0                                               | M0        |
| Lowest Python version               | 3.13 with one abi3 wheel per platform                                                                                                                 | M0        |
| Platforms with wheels               | Linux x86\_64 and aarch64 (glibc and musl), macOS arm64 and x86\_64, Windows x86\_64                                                                  | M0        |
| Benchmark machine                   | One fixed, named machine, with its cores and memory, for every published number. GitHub runners only catch regressions                                | M2        |
| GPU for network tests               | None in CI: networks get CPU smoke tests. Accuracy runs on a GPU, on demand                                                                           | M7        |
| Secrets for hosted and gated models | None: `TimeGPT` and gated checkpoints are tested against recorded responses. Live tests run only once a Nixtla key and a Hugging Face token are added | M8        |
| Docs hosting                        | GitHub Pages, deployed by the docs workflow                                                                                                           | M0        |
| Releases before 0.1.0               | A pre-release `0.1.0aN` on PyPI after each milestone                                                                                                  | M1        |

Three choices are already made: the first release holds the whole design, the docs are built with Zensical, and the licence is Apache-2.0.

## Stack and versions

The stack is Polars for data, Rust for per-series numerics, PyTorch with Lightning for networks, and one tool per job around them. Package versions are the latest on PyPI and crates.io on 21 December 2026; M0 pins them in the lock files.

| Area                         | Choice                                                                             | Version                                          | Job                                                   |
| ---------------------------- | ---------------------------------------------------------------------------------- | ------------------------------------------------ | ----------------------------------------------------- |
| Data engine                  | Polars                                                                             | 2.2.0                                            | Every reshaping, join, window and aggregation         |
| Python                       | CPython                                                                            | 3.13 or later                                    | Minimum supported interpreter                             |
| Core dependencies            | polars, numpy, scipy                                                               | 2.2.0, 2.5.5, 1.18.1                             | Nothing else is installed with `pip install zukunft`  |
| Kernels                      | Rust, stable toolchain                                                             | 1.97 built the probe; M0 pins the current stable | Statistical models, calculators, estimators that loop |
| Plugin bridge                | pyo3, pyo3-polars, polars crate                                                    | 0.29, 0.28.0, 0.55                               | Exposes kernels as Polars expressions                 |
| Build                        | maturin                                                                            | 1.16.0                                           | Builds the mixed Rust and Python wheel                |
| Environments                 | uv                                                                                 | 0.14.0                Layer imports              | import-linter                                         |
| Typing                       | pyrefly, with ty as a second opinion                                               |
| Docstring presence and shape | ruff `D` with the NumPy convention; `tools/check_api.py` for sections and examples |
| Examples run                 | pytest doctest collection                                                          |
| No pandas, no prints         | ruff `TID251`, `T20`                                                               |
| Rust rules                   | clippy lints in the workspace `Cargo.toml`                                         |
| Coverage                     | 100% of `src/zukunft` lines, the bar kedro sets for itself                         |

## Performance rules

Each kind of work has one place where it runs, and a work package is done only when its benchmark is no slower than the reference library on the benchmark machine.

| Work                                                                                                        | Runs in                     | Rule                                                                              |
| ----------------------------------------------------------------------------------------------------------- | --------------------------- | --------------------------------------------------------------------------------- |
| Masking, grids, lags, rolling statistics, joins, metrics, bottom-up sums                                    | Polars lazy expressions     | No user-defined function; the plan must run on the streaming engine               |
| A numerical recursion over one series: model fit, filtering, simulation, entropy and complexity calculators | Rust kernels                | An aggregation or elementwise expression plugin; one call per series or per chunk |
| Dense or sparse algebra over many series at once: reconciliation, stacking                                  | NumPy and SciPy             | One call per model and cutoff, never per series                                   |
| Gradient boosting                                                                                           | The estimator’s own threads | The training frame is handed over once, as float32                                |
| Networks                                                                                                    | PyTorch through Lightning   | Windows are sampled from arrays built once per fit                                |

- **Measure before a kernel.** A calculation moves from Polars to Rust only when a benchmark shows the expression form is the bottleneck.
- **Batches bound memory.** A fit collects one batch of series at a time. The batch size is a setting with a default chosen on the benchmark machine.
- **One pass per step, not per series.** Direct models build one frame per step or block. The recursive loop evaluates features once per step over all series.
- **Threads are Polars’ threads.** Kernels do not start their own pools. Estimators and PyTorch keep theirs, and the benchmark protocol fixes every count.
- **Release gates.** For each statistical model: total time no worse than statsforecast after its compilation warm-up, on M4 monthly. For tabular models: feature building and backtest no worse than mlforecast on M4 daily. A missed gate is investigated with a profile; it is not waived.

## Testing and correctness

Correctness is proven against other libraries: every algorithm has a reference check, and its tolerance is fixed here before the code is written.

### Test layers

| Layer       | Location                            | Checks                                                                                           | Needs                                           |
| ----------- | ----------------------------------- | ------------------------------------------------------------------------------------------------ | ----------------------------------------------- |
| Rust unit   | `crates/*/src`, run by `cargo test` | Optimisers on known functions, recursions against hand-computed values, invariants with proptest | Rust only                                       |
| Unit        | `tests/unit`                        | One function on a tiny frame; every error message                                                | Core install                                    |
| Property    | `tests/property`                    | Invariants, generated with hypothesis                                                            | Core install                                    |
| Reference   | `tests/reference`                   | Parity with other libraries on golden Parquet files                                              | Core install; no reference library at test time |
| Ported      | `tests/ported`                      | Test cases copied from statsforecast, mlforecast and statsmodels, rewritten to the zukunft API   | Core install                                    |
| Integration | `tests/integration`                 | Fit, predict, backtest, save and load, end to end, per extra                                     | The extra under test                            |
| Docs        | Docstrings and `docs/**/*.ipynb`    | Every example and every notebook runs                                                            | Docs group                                      |

### Golden fixtures

1. `tools/reference/generate.py` runs each reference library on the fixture panel, inside the `reference` dependency group.
2. It writes forecasts, fitted values, parameters and likelihoods to `tests/reference/data/*.parquet`, and the library versions and seeds to `manifest.json`.
3. The default test run reads only these files, so it installs none of the reference libraries.
4. A nightly workflow regenerates the fixtures with the newest releases and fails when a value moves beyond its tolerance.

The fixture panel has about 60 series: samples of every frequency from M3 and M4, plus synthetic edge cases. The edge cases are a constant series, all zeros, one spike, fewer than two seasons, trailing nulls, negative values, values near 1e9 and intermittent demand.

### Reference checks and tolerances

| zukunft part                                                                                    | Reference                  | Compared                                                | Tolerance                                                                                                                 |
| ----------------------------------------------------------------------------------------------- | -------------------------- | ------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| Baselines, window averages, smoothing with fixed parameters, Croston classic, ADIDA, IMAPA, TSB | statsforecast              | Forecasts, fitted values                                | Relative 1e-8                                                                                                             |
| Smoothing, ETS, Theta and CES with estimated parameters                                         | statsforecast              | Forecasts; log-likelihood                               | Forecasts relative 1e-3; likelihood no lower than the reference by more than 1e-6 relative                                |
| ARIMA with a fixed order, with and without regressors                                           | statsforecast, statsmodels | Coefficients, likelihood, forecasts                     | Relative 1e-4                                                                                                             |
| `AutoARIMA`, `AutoETS`, `AutoTheta`, `AutoCES`, `AutoMFLES`, `AutoTBATS`                        | statsforecast              | Selected model; information criterion; accuracy         | Same selection on at least 95% of fixture series; elsewhere a criterion no worse; MASE on the M3 and M4 samples within 1% |
| `MSTL`, `MFLES`, `TBATS`, `ARCH`, `GARCH`                                                       | statsforecast              | Components, forecasts                                   | Relative 1e-3                                                                                                             |
| Prediction intervals of statistical models                                                      | statsforecast              | Quantiles                                               | Relative 1e-3                                                                                                             |
| Lag, rolling and expanding features; target transforms                                          | mlforecast                 | The feature frame                                       | Relative 1e-10                                                                                                            |
| Recursive and direct forecasts with LightGBM                                                    | mlforecast                 | Predictions from the same features, parameters and seed | Relative 1e-6                                                                                                             |
| Conformal intervals                                                                             | mlforecast                 | Quantiles from the same residuals                       | Relative 1e-8                                                                                                             |
| Metrics                                                                                         | utilsforecast, sktime      | Every metric                                            | Relative 1e-12                                                                                                            |
| Reconciliation, every method                                                                    | hierarchicalforecast       | Reconciled forecasts                                    | Relative 1e-8                                                                                                             |
| `zk.ts` calculators                                                                             | tsfresh                    | Every calculator on the fixture panel                   | Relative 1e-8                                                                                                             |
| Network losses, scalers, window sampling                                                        | neuralforecast             | Values on fixed tensors                                 | Relative 1e-6                                                                                                             |
| Networks end to end                                                                             | neuralforecast             | Accuracy on the benchmark samples with fixed seeds      | MASE within 5%                                                                                                            |
| Pretrained adapters                                                                             | Each model’s own package   | Quantiles for the same checkpoint and input             | Relative 1e-5                                                                                                             |

A tolerance is part of the specification. A change to one is recorded in the changelog with its reason.

### Properties

- **Row order.** Shuffling the input never changes a result.
- **No look-ahead.** Changing a value after the cutoff, in a column that is not readable there, never changes a forecast.
- **`as_of` composes.** `as_of(c1)` then `as_of(c2)` with an earlier `c2` equals `as_of(c2)` alone.
- **Round trips.** Inverting a transform returns the input, and a saved and loaded `Fitted` predicts the same frame.
- **Equivariance.** Multiplying the target by a constant multiplies the forecasts of scale-free models, and shifting every timestamp shifts nothing else.
- **Schema.** Every result has exactly the output schema, sorted, with quantiles that never cross.
- **One code path.** A backtest fold equals `forecast` on `panel.as_of(cutoff)`, and the `base` scenario equals `predict`.

### Ported tests and coverage

- **Ported tests keep their origin.** Each file names its source project, file and commit, the source licence is listed in `NOTICE`, and the cases are rewritten to the zukunft API. The statsmodels cases bring values validated against R as a third reference.
- **Coverage gates.** 100% of `src/zukunft` lines across the core and extras jobs together, and 90% of Rust lines measured with cargo-llvm-cov.

## Benchmarks

Benchmarks compare zukunft with statsforecast and mlforecast on M3, M4 and VN1, on one machine, and publish time, memory and accuracy side by side.

| Suite         | zukunft                                                                                                | Compared with                                        | Datasets                         |
| ------------- | ------------------------------------------------------------------------------------------------------ | ---------------------------------------------------- | -------------------------------- |
| `statistical` | `SeasonalNaive`, `AutoETS`, `AutoARIMA`, `AutoTheta`, `AutoCES`, `Croston(method="optimized")`, `MSTL` | statsforecast                                        | M3; M4, all six frequencies; VN1 |
| `tabular`     | `Recursive` and `Direct` with LightGBM, on the same lags, rolling means and calendar features          | mlforecast with LightGBM                             | M4 daily and hourly; VN1         |
| `features`    | `panel.featurize` alone; `zk.ts.efficient`                                                             | mlforecast preprocessing; tsfresh                    | M4 daily; VN1                    |
| `backtest`    | Five expanding folds of the statistical and tabular suites                                             | The cross-validation of statsforecast and mlforecast | M4 monthly; VN1                  |
| `neural`      | `NHITS`, `NBEATS`, `PatchTST`, `TFT`                                                                   | neuralforecast                                       | M4 hourly and monthly samples    |
| `smoke`       | A two-minute cut of every suite                                                                        | The stored baseline                                  | M3 monthly                       |

### Protocol

- **One machine.** Its CPU, core count and memory are printed on the results page.
- **One process per cell.** Each library, model and dataset runs in a fresh process, three times; the median is reported.
- **Equal threads.** Polars, the Numba-based libraries, LightGBM and BLAS all get the same thread count.
- **Cold and warm.** Libraries that compile on first call are reported twice: with the compilation and after it.
- **The dataset’s own rules.** Horizon, season and test split follow each competition. Accuracy is MASE and sMAPE, plus OWA on M4.
- **A time limit per cell.** A library that exceeds it on the full data runs on a stated sample and is marked.
- **Pinned versions,** printed on the page from the lock file.

Each cell records fit seconds, predict seconds, peak resident memory and accuracy.

### From run to page

1. `just bench-release` writes `benchmarks/results/{date}-{machine}.json` by default. Use `--suite <suite>` for a subset. Only verified full reports are published.
2. A notebook in `docs/benchmarks/` reads that file and draws the tables and charts, so the published page can be rebuilt from the repository.
3. The `smoke` suite runs in CI on every change and fails when a cell is more than 20% slower than the stored baseline.
4. The full suites run on the benchmark machine at the end of every milestone that changes them.

For local development, `just bench` runs the synthetic pytest-benchmark cases in `benchmarks/micro/`. The isolated smoke and release commands share the measurement loop in `benchmarks/release.py`. See the [benchmark protocol](benchmarks/README.md) for setup and comparisons.

## Documentation

The docs follow Diátaxis: tutorials, how-to guides, reference and explanation are four separate sections, and every feature of the design appears in at least one tutorial or how-to guide.

```text
docs/
├── index.md
├── getting-started/     # install, a first forecast in ten lines
├── tutorials/           # learn by doing, end to end on zk.datasets
├── how-to/              # one task per page, grouped by area
├── reference/
│   ├── api/             # one page per namespace, generated from docstrings
│   ├── models.md        # the catalogue: class, family, roles read, uncertainty offered
│   ├── schemas.md       # output schema, state frames, report frames
│   └── glossary.md
├── explanation/         # roles and availability, the cutoff, the clamp rule, execution
├── benchmarks/          # notebooks that render benchmarks/results
└── development/         # contributing, architecture, testing, releasing
```

| Section       | Answers               | Form                                                 | Examples                                                                                                                                                                        |
| ------------- | --------------------- | ---------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Tutorials     | “Teach me”            | Executed notebooks, one dataset from start to finish | A first forecast; features and gradient boosting; statistical models and intervals; backtesting and choosing a model; hierarchies; scenarios; networks; pretrained models       |
| How-to guides | “How do I ...”        | Executed notebooks, one task each                    | Declare leads and delays; write a custom transform; add a model; build an ensemble; tune with Optuna; reconcile a hierarchy; forecast a panel larger than memory; save and load |
| Reference     | “What exactly is ...” | Generated from docstrings; tables                    | The API by namespace; the model catalogue; every schema                                                                                                                         |
| Explanation   | “Why is it so”        | Markdown, no steps                                   | Roles and availability; the cutoff as data; the clamp rule; lazy data and eager models; the layers                                                                              |

### Site configuration

Zensical builds the site from `zensical.toml`. This configuration was built in the sandbox with a NumPy-style docstring and an executed notebook.

```toml
[project]
site_name = "zukunft"
docs_dir = "docs"

[project.plugins.search]

[project.plugins.mkdocs-jupyter]
execute = true

[project.plugins.mkdocstrings.handlers.python]
paths = ["src"]

[project.plugins.mkdocstrings.handlers.python.options]
docstring_style = "numpy"
show_source = false
separate_signature = true
show_root_heading = true
```

An API page is one line per namespace, such as `::: zukunft.models` in `docs/reference/api/models.md`.

### Rules

- **Every page with code is a notebook.** Notebooks are committed without outputs and executed at build time, so a failing cell fails the build.
- **Notebooks are fast.** Each runs in under a minute on CI, on a sample from `zk.datasets`. Benchmark pages read stored results instead of computing them.
- **The docstring is the reference.** Prose pages link to the API and never repeat a signature.
- **Each form keeps to its job.** A tutorial makes every choice for the reader. A how-to guide solves one task and is titled with it. Reference states facts. Explanation has no steps.
- **Docs ship with the code.** A work package is not done until its reference entry and its tutorial or how-to section exist.

### Completeness checks

| Check                             | Tool                                               | Fails when                                                                                                      |
| --------------------------------- | -------------------------------------------------- | --------------------------------------------------------------------------------------------------------------- |
| Every public object is documented | `tools/check_api.py`, built on griffe              | A name in a namespace’s `__all__` has no reference page, or its docstring lacks Parameters, Returns or Examples |
| Every feature is taught           | `docs/coverage.toml` and `tools/check_coverage.py` | A row of the design’s implementation list maps to no tutorial or how-to guide                                   |
| Every example runs                | pytest doctests; the Zensical build                | A docstring example or notebook cell raises                                                                     |
| Links and spelling                | lychee; typos                                      | A link is dead or a word is misspelled                                                                          |

## CI and release

Six GitHub workflows cover linting, testing, reference parity, docs, benchmarks and releases.

| Workflow        | Runs on                                      | Jobs                                                                                                                                                                                                        |
| --------------- | -------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lint.yml`      | Every change                                 | ruff, import-linter, pyrefly, ty (reports only), `cargo fmt`, clippy, typos, validate-pyproject                                                                                                             |
| `test.yml`      | Every change                                 | Build the extension per platform; pytest with coverage on Linux, macOS and Windows, on the lowest and the newest Python; `cargo test`; one job per extra; one job on the lowest allowed dependency versions |
| `docs.yml`      | Every change (build); releases (deploy)      | Zensical build with executed notebooks; the completeness checks; deploy to GitHub Pages                                                                                                                     |
| `reference.yml` | Nightly                                      | Regenerate fixtures with the newest reference releases and run parity; run the suite on the newest Polars release and pre-release; report any failure                                                       |
| `benchmark.yml` | Every change (smoke); manual dispatch (full) | The smoke suite against its baseline; the full suites on the benchmark machine, committing results                                                                                                          |
| `release.yml`   | A version tag                                | Build wheels and the sdist; test each wheel; publish to PyPI; create the GitHub release                                                                                                                     |

### Release steps

1. Bump the version in the workspace `Cargo.toml`; maturin gives the Python package the same version.
2. Update the changelog for the release.
3. Tag. `release.yml` builds one abi3 wheel per platform with the maturin action, plus the sdist.
4. Each wheel is installed into a clean environment and runs the smoke tests.
5. The wheels are published to PyPI by trusted publishing, so the repository holds no token.
6. The docs for the tag are deployed and the GitHub release is created from the changelog.

- **One wheel per platform.** The extension is built against the stable ABI for Python 3.13, so a wheel serves every later Python.
- **Pre-releases per milestone.** `0.1.0a1` follows M1, and `0.1.0` follows M9.
- **Polars compatibility is watched nightly.** The package requires `polars>=2.2`. The nightly job is the early warning that a new Polars no longer loads the plugin.

## Milestones

Ten milestones lead to release 0.1.0. Once the frames exist, three tracks run in parallel: the forecaster, the kernels and the networks.

*Diagram: Three tracks run in parallel between the scaffold and the release (milestones · ten milestones on three parallel tracks)*

A track depends only on the box to its left, with one exception: M4 needs M3 for the native intervals of statistical models.

Each milestone closes with an exit gate, a pre-release and a full benchmark run of the suites it touches. The tables give one line per work package.

A work package is complete when five things hold:

1. `just check` is green.
2. Its reference tests exist and meet the tolerance this guide sets.
3. Every new public object is typed, has a NumPy docstring with a running example, and is in `__all__`.
4. Its reference entry and its tutorial or how-to section exist.
5. Where it has a performance gate, its benchmark cell exists and is inside the gate.

### M0 Scaffold

Exit gate: `just check` is green on an empty package on every platform, a wheel with one probe kernel installs and runs, and the docs site deploys.

| Package | Delivers                                                                                                                                |
| ------- | --------------------------------------------------------------------------------------------------------------------------------------- |
| WP-0.1  | Repository skeleton: licence, `NOTICE`, README, and `CONTRIBUTING.md` with the code standards                                           |
| WP-0.2  | `mise.toml`, `rust-toolchain.toml`, `pyproject.toml`, `uv.lock`, `justfile`                                                             |
| WP-0.3  | The Rust workspace with both crates, the `Model` trait, `export_model!`, and the smoothing probe kernel reachable as `zukunft._kernels` |
| WP-0.4  | pre-commit, ruff, pyrefly, ty, import-linter and clippy configuration                                                                   |
| WP-0.5  | The six workflows; a release dry run to TestPyPI                                                                                        |
| WP-0.6  | The docs skeleton in Zensical with the Diátaxis tree, one generated API page and one executed notebook                                  |
| WP-0.7  | Test layout, the fixture generator skeleton, and the checks of Verified mechanics as tests                                              |

### M1 Frames

Exit gate: the mechanics and property tests pass on shuffled input, and every metric equals its reference to 1e-12.

| Package | Delivers                                                                                     |
| ------- | -------------------------------------------------------------------------------------------- |
| WP-1.1  | `Roles` and `Panel`: construction, selectors, `replace`, reserved names, the cutoff rule     |
| WP-1.2  | `as_of`, the regular grid, `extend`, the step index                                          |
| WP-1.3  | `validate` and `profile`                                                                     |
| WP-1.4  | `zk.lag`, `zk.lags`, lag columns, `featurize`, bind checks including the `.over()` detection |
| WP-1.5  | The scopes: `zk.window`, `zk.history`, `zk.across`                                           |
| WP-1.6  | `zk.fourier` and `zk.holidays`                                                               |
| WP-1.7  | `zk.splits` and cutoffs frames                                                               |
| WP-1.8  | The output schema, `with_actual`, point metrics, `evaluate`, `select`                        |
| WP-1.9  | `zk.datasets`: M3, M4, VN1 and synthetic panels, which the benchmarks need from M2 on        |

### M2 Stages and tabular models

Exit gate: feature frames and LightGBM forecasts match mlforecast within tolerance, and the `tabular`, `features` and `backtest` suites meet their gates.

| Package | Delivers                                                                                                                        |
| ------- | ------------------------------------------------------------------------------------------------------------------------------- |
| WP-2.1  | The stage protocol and state frames; preprocessing stages `fill_gaps`, `impute`, `censor`, `mask`, `with_columns`               |
| WP-2.2  | Transforms `log1p`, `scale`, `diff`, `detrend`, `deseasonalize` and `custom`                                                    |
| WP-2.3  | Model base, `Capabilities`, the two protocols, `zk.Batch`, `check_model`                                                        |
| WP-2.4  | Estimator adapters for scikit-learn, LightGBM, XGBoost and CatBoost                                                             |
| WP-2.5  | `Direct` with `block` and `steps`; `MultiOutput`                                                                                |
| WP-2.6  | `Recursive` with `lookback` and `observed="hold"`                                                                               |
| WP-2.7  | `Forecaster`, bind, `zk.explain`, `fit`, `predict`, `forecast`, `inputs`, `training_frame`, `report`, fallback, `where`, `sink` |
| WP-2.8  | `zk.backtest` with its refit modes, `gap` and `insample`; `check_leakage`                                                       |
| WP-2.9  | `save` and `load`                                                                                                               |
| WP-2.10 | The benchmark harness and the three suites against mlforecast                                                                   |

### M3 Statistical tier 1

Exit gate: every tier-1 model meets its parity tolerance against statsforecast, and the `statistical` suite meets its gate against statsforecast.

| Package | Delivers                                                                                                                           |
| ------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| WP-3.1  | Core numerics: Nelder-Mead, BFGS, line search, autocorrelation, differencing, unit-root and seasonality tests, the normal quantile |
| WP-3.2  | The statistical base in Python: fit, predict, update, insample and residual plans over the kernel wrapper                          |
| WP-3.3  | The six baselines and `Constant`                                                                                                   |
| WP-3.4  | `SimpleExponentialSmoothing`, `SeasonalExponentialSmoothing`, `Holt`, `HoltWinters`                                                |
| WP-3.5  | The ETS state space and `AutoETS`                                                                                                  |
| WP-3.6  | `ARIMA` and `AutoRegressive`, with `known=` regressors                                                                             |
| WP-3.7  | `AutoARIMA`                                                                                                                        |
| WP-3.8  | `Theta` with its four methods and `AutoTheta`                                                                                      |
| WP-3.9  | `Croston` with its three methods, `ADIDA`, `IMAPA`, `TSB`                                                                          |
| WP-3.10 | The kernel-backed transforms `boxcox` and `auto_diff`                                                                              |
| WP-3.11 | Simulation, components and native intervals for every tier-1 model                                                                 |
| WP-3.12 | The `statistical` suite against statsforecast                                                                                      |

### M4 Uncertainty and combination

Exit gate: conformal intervals reach their nominal coverage on synthetic data and match mlforecast on shared residuals, and an ensemble backtests without reading its own test folds.

| Package | Delivers                                                                                                         |
| ------- | ---------------------------------------------------------------------------------------------------------------- |
| WP-4.1  | Quantile plumbing, `zk.interval`, `native`                                                                       |
| WP-4.2  | `quantile_regression`                                                                                            |
| WP-4.3  | `conformal` with both methods, `by=` and `transfer=`                                                             |
| WP-4.4  | `bootstrap` and `fitted.sample` for every family, joint and independent                                          |
| WP-4.5  | `Ensemble` with its five methods; `zk.weights`, `zk.combine`                                                     |
| WP-4.6  | `Stack`, `Bag`, `Residual`, `Hurdle`                                                                             |
| WP-4.7  | Adjustments `multiplier`, `clip`, `round`; the metrics `pinball`, `crps`, `coverage`, `winkler`, `cost`, `skill` |

### M5 Decisions around forecasts

Exit gate: every reconciliation method matches hierarchicalforecast, a tuning study runs end to end, and the `base` scenario equals `predict`.

| Package | Delivers                                                                            |
| ------- | ----------------------------------------------------------------------------------- |
| WP-5.1  | `zk.objective`, `zk.tune`, `zk.Tuned`, `zk.spaces` for the estimators               |
| WP-5.2  | `zk.Routed`                                                                         |
| WP-5.3  | `zk.Hierarchy`, `panel.aggregate`, `hier.matrix`                                    |
| WP-5.4  | `reconcile` with every method, `nonnegative`, and reconciliation of sample paths    |
| WP-5.5  | `zk.scenarios`: `predict`, `sample`, `compare`, `check`, `sweep`, `counterfactual`  |
| WP-5.6  | `zk.outliers` with its detectors, the `outliers` preprocessing stage, `zk.override` |

### M6 Statistical tier 2 and calculators

Exit gate: tier-2 models meet their tolerances against statsforecast, and every calculator matches tsfresh.

| Package | Delivers                                                                |
| ------- | ----------------------------------------------------------------------- |
| WP-6.1  | `MSTL`                                                                  |
| WP-6.2  | `MFLES` and `AutoMFLES`                                                 |
| WP-6.3  | `TBATS` and `AutoTBATS`                                                 |
| WP-6.4  | `AutoCES`                                                               |
| WP-6.5  | `ARCH` and `GARCH`                                                      |
| WP-6.6  | The `zk.ts` calculators that are Polars expressions                     |
| WP-6.7  | The `zk.ts` calculators that are kernels; the presets; `zk.ts.relevant` |

### M7 Networks

Exit gate: every network trains on a toy panel and beats the seasonal naive forecast there, and the first set is within 5% of neuralforecast on the `neural` suite.

| Package | Delivers                                                                                                               |
| ------- | ---------------------------------------------------------------------------------------------------------------------- |
| WP-7.1  | The Lightning trainer: window data module, point, quantile and distribution losses, scalers, early stopping with refit |
| WP-7.2  | The first set, one package each: `MLP`, `NBEATS`, `NHITS`, `TiDE`, `DeepAR`, `TFT`, `PatchTST`                         |
| WP-7.3  | The next 26 networks, one package each, ordered by their use in published benchmarks                                   |
| WP-7.4  | `StemGNN`, `TimeLLM`, `HINT`                                                                                           |
| WP-7.5  | `zk.spaces` for the networks; the `neural` suite                                                                       |

### M8 Pretrained models

Exit gate: each adapter reproduces its upstream package’s quantiles for a fixed checkpoint and input.

| Package | Delivers                                                                                       |
| ------- | ---------------------------------------------------------------------------------------------- |
| WP-8.1  | The adapter base: zero-shot fit, `context=`, `revision=`, quantile interpolation, role support |
| WP-8.2  | `Chronos`, `TimesFM`                                                                           |
| WP-8.3  | `Moirai`, `TiRex`, `Toto`                                                                      |
| WP-8.4  | `TTM`, `FlowState`                                                                             |
| WP-8.5  | `TimeGPT`, tested on recorded responses                                                        |

### M9 Finish and release

Exit gate: the completeness checks pass, every benchmark page is published from the benchmark machine, wheels exist for every platform, and 0.1.0 is on PyPI.

| Package | Delivers                                                                                      |
| ------- | --------------------------------------------------------------------------------------------- |
| WP-9.1  | `zk.plots`, all 18 charts                                                                     |
| WP-9.2  | The remaining `zk.datasets` loaders                                                           |
| WP-9.3  | A docs audit against the design’s implementation list; the explanation pages                  |
| WP-9.4  | The full benchmark run and its report pages                                                   |
| WP-9.5  | A final comparison of the public API with the design tab, the changelog and the 0.1.0 release |

## Risks and sources

Seven risks could slow the build, and each has a guard that is already part of this guide.

| Risk                                        | Why it matters                                                                                                                         | Guard                                                                                                    |
| ------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| The plugin bridge trails Polars             | pyo3-polars 0.28 builds against the Polars crate 0.55, while the Python package is at 2.2. It loads today; a later Polars may break it | Only `zukunft-plugin` depends on the bridge; the nightly job tests the newest Polars and its pre-release |
| Zensical is young                           | It is at 0.1.7, and its notebook support is recent                                                                                     | The version is pinned, the config is minimal, and CI builds the docs on every change                     |
| Parity with automatic models is statistical | Two correct optimisers can select different models on the same series                                                                  | Tolerances by tier, fixed before coding                                                                  |
| Volume of the catalogue                     | 29 kernels, 36 networks and 8 adapters are most of the work                                                                            | One package per model, a shared trait and trainer, three parallel tracks                                 |
| Detecting `.over()` inside a feature        | Polars offers no direct test; the check reads the serialized expression                                                                | A canary test fails loudly if a Polars release renames the node                                          |
| Unfair benchmarks                           | Thread counts, compilation and data splits change rankings                                                                             | The protocol; every number published with machine, versions and settings                                 |
| Upstream churn in pretrained packages       | Each of the 8 families has its own package and release rhythm                                                                          | Adapters are optional extras, pinned, and tested on recorded outputs                                     |

### Sources

- [functime](https://github.com/functime-org/functime): layout of a mixed Rust and Python package, its code conventions, `justfile`, pyrefly and maturin configuration.
- [kedro](https://github.com/kedro-org/kedro): import contracts, the coverage gate, the docs tree and its Zensical configuration.
- [Zensical announcement by the Material for MkDocs team](https://squidfunk.github.io/mkdocs-material/blog/2025/11/05/zensical/): the status of both projects.
- [Polars 2.2.0 release](https://zenodo.org/records/24510883) and the [Polars 2.0 upgrade guide](https://docs.pola.rs/releases/upgrade/2/): the engine and ordering behaviour the mechanics rely on.
- [pyo3-polars](https://lib.rs/crates/pyo3-polars): the plugin bridge and its release history.
- PyPI and crates.io, read on 21 December 2026, for every version in Stack and versions.
- A sandbox run on Polars 2.2.0 for every row of Verified mechanics.
