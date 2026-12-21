# Verification report for 0.1.0

The measurements below were made during development on an Apple M2 Pro
with CPU training. The results preserve the version reported by each
process, including the local 0.1.0a1 builds used before the release version
change. The [benchmark notebook](../benchmarks/results.ipynb)
includes the machine details, package versions, timing, memory and accuracy.

## Checks completed

The Apple Silicon wheel uses the CPython 3.13 stable ABI. The same
wheel passed installation, import, prediction and persistence checks in
clean CPython 3.13, 3.14 and 3.15 environments. The package resolver
rejected Python 3.12. We also ran the core test suite on macOS and Linux
ARM64 with Python 3.13, Polars 2.2.0, NumPy 2.1.0 and SciPy 1.14.1.
The [dependency guide](../reference/dependencies.md) lists the separate
requirements of the optional model runtimes.

We tested each of the 13 extras in a separate Python 3.13 environment,
then combined their line coverage with the core, documentation and
source-only checks. Together they covered all 6,403 executable Python
lines. The instrumented Rust suite covered over 97% of lines, including
calls from Python through the Polars expression plugin. Optional tests
skip when their runtime is absent from an individual environment.

The Rust suite has 33 tests, including five properties that each run
256 generated cases. The Python suites exercise the public API, package
installation, saved models and reference fixtures. The numerical results
below use the release build of the Polars extension.

- Statistical tests use 70 fixture histories and a separate monthly
  boundary case. The tests cover 621 supported smoothing and automatic
  selection fits, 44 fixed-order ARIMA regressions, 16 joint regression
  controls, 70 AutoARIMA selections, 128 MSTL comparisons and 284 volatility
  cases. Separate fixtures cover SciPy's older Fortran SLSQP solver and the
  implementation introduced in 1.16. The reference wheels also differ in
  whether they fuse multiplication and addition during variance estimation.
  On Linux x86-64 with SciPy 1.16 or later, the test selects a StatsForecast
  fixture by the OpenBLAS kernel loaded by SciPy. The Haswell, SkylakeX and
  Nehalem kernels round intermediate results differently. The fixtures use
  the same inputs and tolerances on every host.
- The ARCH and GARCH checks covered Apple Silicon and Linux on ARM64 and
  x86-64. The fitted coefficients matched StatsForecast in 2,556 fits
  across SciPy 1.11.3, 1.17.1 and 1.18.1. The Linux x86-64 comparison
  initially used an emulated Rust kernel with a native Python solver.
  We then tested the native Linux x86-64 wheel against StatsForecast
  2.1.1 on all three OpenBLAS kernels. The full Polars extension was
  also tested on Linux ARM64 and macOS. The
  1.11.3 results are historical reference data. Generating the older
  SLSQP fixtures with SciPy 1.14.1 on Apple Silicon produced identical
  values on Python 3.13.
- The 70 AutoARIMA orders matched StatsForecast. AutoETS selected the same
  model on 65 of 67 nonconstant, comparable cases. The other two fits had
  lower AICc. StatsForecast rejected nine smoothing fits involving short
  series or a Holt-Winters period of one. Their exceptions are stored with
  the fixtures.
- AutoTBATS chose the same configuration on 70 of 71 histories. On the
  all-zero input it chose a constant level. Both forecasts were zero and
  both criteria were negative infinity. On the M3 sample the respective
  mean MASE values were 1.871955 and 1.871951. Both scored 2.389925 on M4.
- The calculator tests compare 784 settings from tsfresh 0.22.0 and 19 additional
  datetime, query and matrix profile cases. The reference suites also
  compare 15 scoring metrics and seven hierarchy methods.
- MLForecast checks cover the feature and target matrices, LightGBM
  predictions and conformal quantiles from shared residuals. The direct
  benchmark anchors lag features at the first forecast timestamp for
  every horizon. The recursive benchmark retains the same seven historical
  observations as MLForecast on M4 daily. Its inputs and predictions match
  a full-history run on that sample.
- The conformal coverage test uses 600 independent Gaussian series and
  three held-out steps. The test allows a deviation of 3.5 percentage
  points from the requested 80% interval.
- All 36 neural architectures trained on a small weekly signal with trend
  and beat the seasonal naive MAE on the four-step holdout. The test uses
  100 CPU updates and a local miniature language model for TimeLLM.
- All seven local pretrained families reproduced native quantiles at fixed
  inputs on seeded miniature checkpoints. For Tiny Time Mixers, the checks
  cover both point-only and multi-quantile heads. A separate run compared
  a cached Chronos-T5 tiny checkpoint. Some adapters shared an existing
  PyTorch runtime. Moirai and Toto also passed in separate Python 3.13
  environments with the model code installed as described in the
  [installation instructions](../reference/dependencies.md#moirai-and-toto).
- The TimeGPT test uses [Nixtla’s published AirPassengers forecasts](https://github.com/Nixtla/nixtla/blob/07e6c03d89297d2d4a1309fb45538a2e2339b931/nbs/docs/tutorials/10_uncertainty_quantification_with_quantile_forecasts.ipynb).
  The notebook reports the first five months of a twelve-month forecast
  from `timegpt-1`. Replaying those rows through the Nixtla 0.9.0 Python
  client checked the point forecasts and all nine quantile levels without
  sending data to the service. Live API calls, gated checkpoints, GPU
  training and all combinations of optional dependency versions remain
  unverified.

## Measured performance

The release run completed all 249 planned combinations and 122 matched
comparisons. The JSON file contains 272 measurements because the harness
also measured the faster library at the sample sizes its peers completed.

These warm fit and prediction totals are medians of three independent
processes on an Apple M2 Pro. Each library used one thread and the same
sorted series within a comparison. The monthly horizon is 18 months.
The daily lag comparison uses the complete daily panel. The efficient
preset computes 784 summaries per series.

| Operation | Series | zukunft (s) | Reference (s) |
| --- | ---: | ---: | ---: |
| M4 monthly SeasonalNaive | 48,000 | 1.5533 | 2.8274 |
| M4 monthly optimized Croston | 48,000 | 1.8635 | 2.5195 |
| M4 monthly AutoETS | 32 | 2.5560 | 6.6999 |
| M4 monthly AutoTheta | 32 | 0.0314 | 0.4246 |
| M4 monthly AutoCES | 32 | 0.0740 | 0.1242 |
| M4 monthly MSTL | 32 | 0.1191 | 0.3270 |
| M4 monthly AutoARIMA | 8 | 0.3202 | 15.1164 |
| M4 daily lag features | 4,227 | 0.2310 | 0.3189 |
| M4 daily efficient preset | 32 | 1.7595 | 5.3283 |
| VN1 efficient preset | 32 | 0.1909 | 2.3540 |
| M4 daily Recursive, five folds | 32 | 0.8097 | 0.9102 |
| M4 daily Direct, five folds | 32 | 10.6040 | 10.7687 |
| M4 daily Recursive, one fit and prediction | 4,227 | 17.5712 | 17.5208 |

The monthly reference is StatsForecast 2.1.1. The efficient preset uses
tsfresh 0.22.0 as its reference. The other daily comparisons use
MLForecast 1.1.0. The sample sizes of 32 and 8 follow timeouts at
larger sizes. Their speed ratios apply to those particular series. The
[benchmark report](../benchmarks/results.ipynb) shows individual sizes,
timeouts, cold and warm times, peak memory and accuracy. The three
platform-specific environment locks are in `benchmarks/locks`.

The recursive fit retained the native LightGBM booster between fitting
and prediction. In three paired trials against the previous fit path,
this avoided a model export and reload, saved a median of 20 ms across
five folds and preserved MASE. This measures the effect of the change
within zukunft. The paired results are in `benchmarks/diagnostics/lightgbm.json`.
The difference from MLForecast in the table also includes
the feature and validation code and normal variation in host load.

On all 4,227 daily series, a standalone recursive fit and prediction
took 0.29% longer with zukunft. The difference was smaller than the
variation between replicates. The release criteria for tabular models
apply to feature construction and five-fold validation, measured
separately above.

The same-host smoke run passed the 20% regression check on all five workloads.

## Accuracy checks

The six-step diagnostic holdout is separate from the competition split.
All 86 point forecast comparisons and all 72 available interval comparisons
passed. The largest relative differences were 4.77 × 10⁻⁹ for points and
5.22 × 10⁻⁸ for interval endpoints. All 65 reported selections matched.
The vectors, criteria and selections are in
`benchmarks/diagnostics/statistical.json`. Run
`python -m tools.reference.diagnose` to recreate them.

ARCH and GARCH return a reproducible path starting from seed 1 for each
series. For consistency with StatsForecast, the simulated shock uses the
standard deviation while the native interval uses the conditional variance
as its multiplier. TBATS returns the transformed bound if a forecast
interval crosses the inverse Box-Cox domain. The power search, transformation
and likelihood use the same elementary functions across platforms. A
column-pivoted QR solve initializes full-rank additive models. The
minimum-norm solution remains available for deficient designs.

### Neural forecast accuracy

All eight comparisons below met the 5% relative MASE criterion. Each pair
used the first 128 eligible series in sorted key order and the same final
holdout. The hourly runs used 96 inputs to predict 48 hours. The monthly
runs used 36 inputs to predict 18 months. Each model ran for 100 optimizer
updates with seed 82, 32 series and 32 windows per batch, on one CPU thread.
The reference was NeuralForecast 3.4.1 with PyTorch 2.16.0.

| Architecture | Hourly zukunft | Hourly reference | Monthly zukunft | Monthly reference |
| --- | ---: | ---: | ---: | ---: |
| NHITS | 6.4482 | 6.4482 | 0.9674 | 0.9674 |
| NBEATS | 4.3702 | 4.3702 | 1.0200 | 1.0200 |
| PatchTST | 3.5666 | 3.5666 | 1.1222 | 1.1222 |
| TFT | 7.2711 | 7.2711 | 1.3555 | 1.3555 |

Lower MASE is better. SeasonalNaive scored 1.0489 hourly and 1.9297 monthly.
It outperformed all four networks on this hourly sample. The largest relative
difference between paired MASE scores was below 0.000001%.
Run `python -m tools.reference.neural` in the reference environment to
reproduce the paired accuracy measurements in `benchmarks/diagnostics/neural.json`.

Separate tests compare independently initialized MLP, TiDE, DeepAR, NHITS,
NBEATS, PatchTST and TFT models against fixed tensors from NeuralForecast.
The tests cover raw forward passes, sampled windows with missing input or
target steps at the boundaries, five training losses and forecasts.
The sampled values and availability masks must match exactly before
normalization. The normalized windows and training losses must agree
within a relative tolerance of 10⁻⁶.

The order in which PyTorch sums float32 values changes the last bits of
some masked averages. Subtracting that average from a nearby observation
can amplify the relative difference. A constant twelve-value probe in
`tools/reference/neural_fixture.py` identifies the reduction used on the
current CPU before any model runs. The tests then use NeuralForecast's
results for that reduction. On ARM64, PyTorch 2.11 and 2.16 used different
reductions on the same inputs. Their raw samples and masks were identical.
Run `python -m tools.reference.neural_windows` on each runtime to regenerate
the corresponding fixture and its version manifest.

## Operational limits

- Parquet sinks split results at series boundaries. Independent predictions
  and statistical, direct and conformal draws can run in batches. A rolling
  backtest still materializes a fold, and recursive, multivariate and
  cross-series operations can require a complete panel or forecast.
- Fitted directories contain Parquet state and input snapshots. LightGBM,
  XGBoost, CatBoost and neural weights use native files. The specification
  and general Python estimators rely on pickle. Only load trusted files.
  A restored pretrained adapter can need access to its original checkpoint.
- The planner previews tuning with a seeded trial. Parameters selected
  adaptively, pruned trials and the final winning architecture can change
  the actual fit count. The planner also lists routes with no matching data.
- The hosted release workflow checks all seven platform wheels before
  publication. Local Apple Silicon measurements describe the machine
  and library versions in the [benchmark report](../benchmarks/results.ipynb).
