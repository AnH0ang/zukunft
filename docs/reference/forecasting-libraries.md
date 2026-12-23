# Forecasting libraries

Use this guide to find a forecasting method by its name in another library.
The [model catalog](models.md) lists the inputs and interval methods for
each class. The [airline tutorial](../tutorials/seasonal-models.ipynb) compares
eight models from the core installation on the same folds.

A match in this guide means the same model family or forecasting strategy.
Parameter conventions, optimization, initialization and uncertainty estimates
can differ. The numerical comparisons in
[tests/reference](https://github.com/AnH0ang/zukunft/tree/main/tests/reference)
record the library version and settings for each example.

## sktime

The [sktime forecasting catalog](https://www.sktime.net/docs/api-reference/forecasting/)
includes individual models, estimators from other packages and ways to
combine them. The models below run without installing sktime.

| sktime method | Zukunft equivalent |
| --- | --- |
| NaiveForecaster, last or mean | `Naive()`, `HistoricAverage()` or `WindowAverage(window=7)` |
| Seasonal last or mean | `SeasonalNaive(season=12)`, `SeasonalAverage(season=12)` or `SeasonalWindowAverage` for a limited history |
| Drift | `RandomWalkWithDrift()` |
| PolynomialTrendForecaster, SplineTrendForecaster | `PolynomialTrend(degree=2)`, `SplineTrend(n_knots=5, degree=3, extrapolation="linear")` |
| YfromX | `SklearnModel(estimator, known="price")` per series or `PolynomialTrend(degree=0, known="price")` for least squares with an intercept |
| Direct, recursive, multioutput and direct-recursive reduction | `Direct`, `Recursive`, `MultiOutput` and `DirRec` with a regressor and lag features |
| LTSF linear networks | `Linear`, `DLinear` and `NLinear` with the `torch` extra |
| RBFForecaster, SCINetForecaster | `RBF` for direct forecasts and `SCINet` for a single stack on aligned series |
| Bagging, ensembles and stacking | `Bag`, `Ensemble` and `Stack` |
| Transformations and conformal intervals | A model's `transforms` sequence and `zk.uncertainty.conformal` |
| Sliding and expanding windows | `zk.splits.sliding` and `zk.splits.expanding` with `zk.backtest` |
| ForecastKnownValues | `ForecastKnownValues(schedule)` joins a separate Polars frame on the panel keys and time |
| CurveFitForecaster | `CurveFit(function, origin="first_index")` passes elapsed time to a user-supplied curve |
| ARARForecaster | `ARAR()` shortens the memory of the series and selects four autoregressive lags |
| ArpsExponential, ArpsHarmonic, ArpsHyperbolic | Same names. Set `output="cumulative"` to integrate rates over time |
| BATS | `BATS(season=12)` fits a full set of seasonal effects. Use `season=[7, 365]` for two cycles |
| Prophet, ProphetPiecewiseLinearTrendForecaster | `Prophet()` or `Prophet(trend_only=True)` |
| STLForecaster | `STLForecaster(season=12)` fits separate models to trend, seasonality and residuals |
| ThetaModularForecaster | `ThetaModular(theta_values=[0, 3], weights=[2, 1])` |
| MAPAForecaster | `MAPA(season=12, aggregation_levels=[1, 2, 4])` |

### Fit a decline curve

Use a rate series as the target. An exponential curve has constant fractional
decline. A harmonic curve slows the decline, and a hyperbolic curve estimates
the exponent. Rust evaluates the curves and their integrals. SciPy estimates
the parameters by bounded least squares.

```python
import numpy as np
import polars as pl
import zukunft as zk

t = np.arange(24)
rows = pl.DataFrame({"id": "a", "t": t, "rate": 80 * 0.9**t})
panel = zk.Panel(rows, keys="id", time="t", target="rate", freq="1i")
fc = zk.Forecaster({"decay": zk.models.ArpsExponential(random_state=7)})
pred = fc.forecast(panel, h=3)
np.testing.assert_allclose(pred["pred"], 80 * 0.9 ** np.arange(24, 27))
```

### Compare seasonal patterns

In [Prophet](https://facebook.github.io/prophet/docs/trend_changepoints.html),
a smaller `changepoint_prior_scale` favors fewer changes of slope.
Zukunft uses a Rust solver for the penalized regressions. Linear, flat and
logistic growth are available. Logistic growth uses a fixed `cap` and zero
floor. Supply holiday indicators as known numeric columns. Quantiles simulate
future slope changes and observation noise with a fixed seed. There is no
posterior sampling of the fitted coefficients.

Calendar periods use days. On a monthly grid, compare a low Fourier order
such as `yearly_seasonality=3` with the automatic ten terms. Short monthly
histories may give different estimates across optimizers. BATS uses its own
initialization and AIC search, so its selected components can also differ.
If a forecast would cross the upper limit of a negative Box–Cox power,
BATS reports a domain error. Refit after changing the start of the training
window to preserve seasonal alignment.

`STLForecaster` lets you choose three statistical component models.
`STLForecast` fits an ARIMA model to the seasonally adjusted series.
`ThetaModular` fits one statistical model per theta line. Its default
exponential smoother initializes the level from the first observation.

[MAPA](https://rdrr.io/cran/MAPA/src/R/mapa.forecast.R) aligns blocks at
the cutoff, dropping an incomplete block at the start. Each model forecasts
enough blocks to cover the horizon. Zukunft expands the predictions back
to the original dates and divides sums by the block width before combining
them. This alignment can produce different results from sktime 1.3.0.
Use conformal calibration for intervals on the combined forecasts.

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
| SklearnModel | `SklearnModel(estimator, known=["price", "holiday"])` trains one estimator per series on the rows available at the cutoff |
| UCM on the upstream main branch | `UnobservedComponents(level="local level")`. Other level choices include `"local linear trend"` and `"smooth trend"` |
| [ConformalSeasonalPool](https://nixtlaverse.nixtla.io/statsforecast/docs/models/conformalseasonalpool.html) on the upstream main branch | `ConformalSeasonalPool(season=12, variant="adaptive")` or `variant="fixed"` |

`SklearnModel` takes any compatible regressor with `fit(X, y)` and
`predict(X)`. Each training date contributes one row. The same estimator
can predict a different horizon or new future covariates at the fitted
cutoff. Use `Direct` to pool across series or add lags.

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

### Probabilistic reconciliation

Use [probabilistic reconciliation](https://nixtlaverse.nixtla.io/hierarchicalforecast/probabilistic_methods.html)
when the distribution of totals matters. A sample path adds up at each level.
Marginal quantiles summarize those paths and can differ from sums of the
corresponding leaf quantiles.

| `intervals_method` | How Zukunft constructs sample paths |
| --- | --- |
| `"normality"` | Estimate Gaussian scales from native 80% intervals. Use `covariance_type="full"` or `"shrink"` for residual correlations |
| `"bootstrap"` | Draw consecutive blocks of aligned historical errors, one block per path |
| `"permbu"` | Reorder Gaussian draws using empirical error ranks in Rust. Requires a nested bottom-up hierarchy |

Keep the default uncertainty strategy and error distribution for these
methods. To check coherence, compare a total with its children on each draw.

```python
import polars as pl
import zukunft as zk

data = zk.datasets.synthetic(n_series=3, length=48, h=3)
hier = zk.Hierarchy([], ["id"])
stage = zk.adjustments.reconcile(hier, "bottom_up", intervals_method="permbu")
fc = zk.Forecaster({"walk": zk.models.Naive()}, adjustments=[stage])
fit = fc.fit(data.train.aggregate(hier), h=3)
paths = fit.sample(100, seed=7)
check = paths.group_by("sample", "step").agg(
    total=pl.col("pred").filter(pl.col("id").is_null()).first(),
    children=pl.col("pred").filter(pl.col("id").is_not_null()).sum(),
)
assert (check["total"] - check["children"]).abs().max() < 1e-8
```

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
services and each package's full set of estimator-specific options. The catalog has
no dedicated implementations of Greykite, NeuralProphet, ConvTimeNet,
CINN or most pretrained checkpoints. Other gaps include causal forecasting,
online learning and some prediction interval methods such as EnbPI.
