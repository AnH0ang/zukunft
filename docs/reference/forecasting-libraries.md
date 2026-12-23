# Forecasting libraries

Use this guide to find a forecasting method by its name in another library.
The [model catalog](models.md) lists the inputs and interval methods for
each class. The [airline tutorial](../tutorials/external.ipynb) compares
native and optional estimators on the same folds.

A match in this guide means the same model family or forecasting strategy.
Parameter conventions, optimization, initialization and uncertainty estimates
can differ. The numerical comparisons in
[tests/reference](https://github.com/AnH0ang/zukunft/tree/main/tests/reference)
record the library version and settings for each example.

## sktime

The [sktime forecasting catalog](https://www.sktime.net/docs/api-reference/forecasting/)
includes individual models, estimators from other packages and ways to
combine them. Choose a native class from `zk.models` where available.

| sktime method | Zukunft equivalent |
| --- | --- |
| NaiveForecaster, last or mean | `Naive()`, `HistoricAverage()` or `WindowAverage(window=7)` |
| Seasonal last or mean | `SeasonalNaive(season=12)`, `SeasonalAverage(season=12)` or `SeasonalWindowAverage` for a limited history |
| Drift | `RandomWalkWithDrift()` |
| PolynomialTrendForecaster, SplineTrendForecaster | `PolynomialTrend(degree=2)`, `SplineTrend(n_knots=5, degree=3, extrapolation="linear")` |
| Regression on exogenous values | `PolynomialTrend(degree=0, known="price")` for least squares with an intercept |
| Direct, recursive, multioutput and direct-recursive reduction | `Direct`, `Recursive`, `MultiOutput` and `DirRec` with a regressor and lag features |
| LTSF linear networks | `Linear`, `DLinear` and `NLinear` with the `torch` extra |
| RBFForecaster, SCINetForecaster | `RBF` for direct forecasts and `SCINet` for a single stack on aligned series |
| Bagging, ensembles and stacking | `Bag`, `Ensemble` and `Stack` |
| Transformations and conformal intervals | A model's `transforms` sequence and `zk.uncertainty.conformal` |
| Sliding and expanding windows | `zk.splits.sliding` and `zk.splits.expanding` with `zk.backtest` |

For another [sktime forecaster](https://www.sktime.net/docs/api-reference/sktimeforecastingbasebaseforecaster/),
install `zukunft[sktime]` and the estimator's dependencies. These examples
go directly through the adapter.

| Forecast | Import from | Pass to `zk.models.Sktime` |
| --- | --- | --- |
| Exponential decline curve | `sktime.forecasting.arps_dca` | `ArpsExponential()` |
| ARAR model with prediction intervals | `sktime.forecasting.arar` | `ARARForecaster()` |
| BATS with a 12-month cycle | `sktime.forecasting.bats` | `BATS(sp=12, n_jobs=1)` with `pmdarima` for sktime 1.3 |
| Prophet on calendar dates | `sktime.forecasting.fbprophet` | `Prophet()` with the `prophet` package and `calendar=True` on the adapter |

The adapter clones the estimator per series. Set `multivariate=True` to
fit one joint clone. It uses integer positions unless you set `calendar=True`
for a date or timestamp index whose frequency pandas can infer.
Native quantiles require an estimator with interval support. Estimators that need a horizon during fit must predict
that same horizon. Check that the estimator can be pickled before saving it.

## statsmodels

For [vector autoregression](https://www.statsmodels.org/stable/vector_ar.html),
fit `VAR` to stationary series or `VECM` to cointegrated levels. These models
run with the core installation. Each key identifies one variable. All series
must share their timestamps and forecast origin. Supply a regressor through
`known` only if its values are shared by all series at each time.

```python
import zukunft as zk

data = zk.datasets.synthetic(n_series=3, length=80, h=5)
fc = zk.Forecaster({"vector": zk.models.VAR(lags=4, ic="bic", trend="ct")})
pred = fc.forecast(data.train, h=data.h, quantiles=zk.interval(0.8))
assert pred.height == 3 * data.h
```

With `ic`, the VAR lag count is the maximum candidate. The model compares
orders on common dates and refits the winner. For VECM, `diff_lags` corresponds
to `k_ar_diff` and `rank` to `coint_rank`. For both models, bootstrap paths
propagate each innovation through the joint system.

| [statsmodels time-series model](https://www.statsmodels.org/stable/tsa.html) | Zukunft choice |
| --- | --- |
| AutoReg, ARIMA | Core `AutoRegressive`, `ARIMA`. Set `method="ml"` for the Gaussian likelihood on differenced observations |
| Holt, exponential smoothing, ETS, Theta | Core `Holt`, `HoltWinters`, `AutoETS`, `Theta` or `AutoTheta` |
| [SARIMAX and structural time series](https://www.statsmodels.org/stable/statespace.html) | `SARIMAX` and `UnobservedComponents` |
| [Distributed lags](https://www.statsmodels.org/stable/generated/statsmodels.tsa.ardl.ARDL.html) | `ARDL(lags=2, order=1, known="price")` |
| [STLForecast](https://www.statsmodels.org/stable/generated/statsmodels.tsa.forecasting.stl.STLForecast.html) | `STLForecast(season=12, order=(1, 0, 0))` with an ARIMA second stage |
| Multivariate state-space models | `VARMAX` and `DynamicFactor` |

In core `ARIMA`, pass three seasonal orders and a separate `season`.
In `SARIMAX`, use the statsmodels four-element `seasonal_order`, including
the period. All these models run with the core installation.

Zukunft implements `SARIMAX`, `UnobservedComponents`, `VARMAX` and
`DynamicFactor` with a Rust Kalman filter. SciPy optimizes the Gaussian
likelihood. Use `fit_kwargs={"maxiter": 100, "tol": 1e-8}` to adjust the
iteration limit and convergence tolerance. Fitted coefficients can vary
with initialization and solver settings.

`ARDL` uses conditional least squares in Rust. `STLForecast` decomposes
the series in Rust and fits the native ARIMA state-space model to the
adjusted observations. Use `robust=True` to downweight extreme residuals.
The decomposition accepts `inner_iter` and `outer_iter` in `fit_kwargs`.

These six models require complete, unflagged history.
You can change future known inputs at the fitted origin. Refit
after moving the cutoff or revising historical values. For a differencing
transform, use conformal calibration. Zukunft omits the initial rows
where the lagged observations are unavailable.

## Nixtla

### StatsForecast

Many entries in the [StatsForecast catalog](https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html)
have the same name in `zk.models`. Use `season` for the seasonal period.
For example, `AutoARIMA(season=12)` searches monthly seasonal orders.
Some [upstream classes](https://github.com/Nixtla/statsforecast/blob/main/python/statsforecast/models.py)
share one configurable class in Zukunft.

| StatsForecast method | Zukunft choice |
| --- | --- |
| AutoARIMA, AutoETS, AutoTheta, AutoCES, AutoMFLES, AutoTBATS | Same names. `AutoCES(model="Z")` selects a form. Specify N, S, P or F to fix it |
| SimpleExponentialSmoothingOptimized, SeasonalExponentialSmoothingOptimized | Omit `alpha` on the corresponding smoothing model |
| Holt and HoltWinters | `error_type="A"` for additive errors or `"M"` for multiplicative errors on positive observations |
| OptimizedTheta, DynamicTheta, DynamicOptimizedTheta | `Theta(method="optimized")`, `"dynamic"` or `"dynamic_optimized"` |
| CrostonClassic, CrostonOptimized, CrostonSBA | `Croston(method="classic")`, `"optimized"` or `"sba"` |
| ADIDA, IMAPA, TSB, MSTL, MFLES, TBATS, ARCH and GARCH | Same names |
| ConstantModel, ZeroModel, NaNModel | `Constant(value)`, `Constant(0)`, `Constant(None)`. Missing predictions use Polars nulls |
| SklearnModel | `Direct(estimator, block="all", by="id")` with known regressors and `id` as the series key |
| UCM on the upstream main branch | `UnobservedComponents(level="local level")`. Other level choices include `"local linear trend"` and `"smooth trend"` |
| [ConformalSeasonalPool](https://nixtlaverse.nixtla.io/statsforecast/docs/models/conformalseasonalpool.html) on the upstream main branch | `ConformalSeasonalPool(season=12, variant="adaptive")` or `variant="fixed"` |

The seasonal pool mixes same-phase observations with recent signed seasonal
errors. Its finite-sample quantiles depend on `n_samples`. Use `seed` to repeat
a run in Zukunft. The random draw sequence can differ between libraries.

### NeuralForecast and MLForecast

All 37 architecture names in the
[NeuralForecast model exports](https://github.com/Nixtla/neuralforecast/blob/main/neuralforecast/models/__init__.py)
have corresponding classes in `zk.models`. Use the `torch` extra for training.
For example, `DLinear(context=48, moving_avg_window=7)` projects a moving
average and its residual separately. Use [search spaces](api/spaces.md)
with `zk.tune` for hyperparameter selection.

For [MLForecast](https://nixtlaverse.nixtla.io/mlforecast/forecast.html),
use `Recursive` for a one-step regressor or `Direct` for a separate regressor
at each step. Select sparse horizons with `steps=[7, 14]`. With `block=1`,
map known inputs to steps with `horizon_features={1: ["price_h1"], 2: ["price_h2"]}`
or `horizon_feature_templates=["price_h{h}"]`. Unmapped columns remain shared.
Panel availability rules still apply. `DirRec` uses first-step features and
adds earlier predictions to each later regression.

[Forecasting with Polars features](../tutorials/tabular.ipynb) covers lags,
rolling statistics and direct prediction. [Target transforms](api/transforms.md)
include fixed and automatic differences and standard, robust and min-max scaling.

### HierarchicalForecast

Use [reconciliation methods](https://nixtlaverse.nixtla.io/hierarchicalforecast/methods.html)
through `zk.adjustments.reconcile`. Apply them to an aggregated panel with the
same hierarchy. [Compare the methods on tourism data](../tutorials/hierarchies.ipynb).

| Upstream setting | Zukunft setting |
| --- | --- |
| BottomUp, TopDown, MiddleOut | `method="bottom_up"`, `"top_down"` or `"middle_out"` |
| Proportion of averages | `shares="historical"` uses totals over the training history |
| Average of proportions | `shares="average_proportions"` gives each nonzero period equal weight |
| Forecast proportions | `shares="forecast"` allocates level by level |
| MinTrace | `method="ols"`, `"wls_struct"`, `"wls_var"`, `"mint_cov"`, `"mint_shrink"` or `"emint"` |
| ERM with closed, reg or reg_bu | `method="erm"`, `"erm_reg"` or `"erm_reg_bu"` |

Empirical risk minimization (ERM) fits a map from all base forecasts to
the bottom series. For a forecast of `h` steps, it uses up to `h` recent
dates with fitted values at every level. The regularized versions use
`lambda_reg` to shrink the map toward zero or toward bottom-up allocation.
Zukunft keeps each coefficient aligned with its input node and output leaf.
This follows the [regularized ERM objective](https://doi.org/10.1145/3292500.3330976).
Results can differ from HierarchicalForecast 1.5.3, which reshapes the
coefficients in a different order.

Choose the penalty on earlier validation folds. When the solver reaches
its iteration limit, Zukunft warns and uses the last finite estimate.
Try a larger penalty if a weakly regularized fit fails to converge.

## Diagnostics and scoring

Use [diagnostics](../how-to/diagnostics.ipynb) for stationarity and
autocorrelation checks. The `zk.ts` reductions include `augmented_dickey_fuller`,
[kpss](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.kpss.html),
[ljung_box and box_pierce](https://www.statsmodels.org/stable/generated/statsmodels.stats.diagnostic.acorr_ljungbox.html).

The [forecast scores](api/metrics.md) include median, geometric, logarithmic,
percentage and scaled errors, interval width and constraint violation.
When comparing with [sktime metrics](https://www.sktime.net/docs/api-reference/performance-metrics/),
check zero handling. Ordinary percentage errors omit zero actuals and scaled
errors omit zero scales. The symmetric versions count a pair of zeros as zero.

## Scope of the comparison

This comparison covers regular-grid forecasting, prediction intervals,
diagnostics, evaluation and reconciliation. It excludes unrelated tasks such as
classification and clustering, general econometric inference, hosted forecasting
services and each package's full set of estimator-specific options. Dedicated
implementations of BATS, Prophet and most foundation-model checkpoints remain
outside the native catalog. Compatible sktime estimators can use the adapter
with their own dependencies. Probabilistic reconciliation methods such as
PERMBU also remain outside the catalog.
