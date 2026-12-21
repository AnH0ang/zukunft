# Statistical models and numerical choices

Each series has its own fit. A panel of 300 keys and two statistical
specifications normally gives 600 fits, even when both specifications use
the same columns. The [kernel walkthrough](kernels.md) shows how Polars
passes the observations to Rust and brings the results back.

The [model catalogue](../reference/models.md) lists the available inputs and
uncertainty methods. The [statistical tutorial](../tutorials/statistical.ipynb)
shows how to compare models. This page explains the equations, the fitted
state and what can cause two implementations to disagree. The source paths
below are relative to `crates/zukunft-core/src/`.

## Inspect a fit before comparing forecasts

```python
import zukunft as zk

data = zk.datasets.air_passengers()
forecaster = zk.Forecaster(
    {
        "monthly": zk.models.AutoETS(season=12),
        "decomposed": zk.models.MSTL(season=12),
    }
)
fit = forecaster.fit(data.train, h=12)
diagnostics = fit.state["monthly"].select("selected", "sigma", "loglik", "aic")
components = fit.components()
forecast = fit.predict(quantiles=[0.1, 0.9])
```

`selected` tells you which form won the search. Check `fit.report()` first
if a fallback was configured. The `aic` field stores ordinary Akaike
information criterion where available. Several searches use its small-sample
correction, `AICc = AIC + 2k(k + 1)/(n − k − 1)`, with the parameter count
and effective sample size for that family. Compare candidate criteria within
the same likelihood convention and data scale. For a comparison across
families, use the same [backtest](../tutorials/backtesting.ipynb).

## Baselines and smoothing

In `basic.rs`, let `n` be the number of ordered observations, `s` the
season length in steps and `k` the forecast step starting at one. Seasonal
models keep the phase due next at the front of the fitted cycle.

| Model | Fitted state and forecast | Implication |
| --- | --- | --- |
| `Constant` | Store `value` and return it at every step. The default is zero. `None` yields null predictions. | A numeric constant has zero native forecast spread. |
| `HistoricAverage` | Use the mean of the full history for every fitted and future value. | Fitted values include information from later training rows. Use held-out rows to assess forecasting error. |
| `Naive` | Carry the most recent observation forward. | The first fitted value is null. The native forecast standard error grows as `sigma × sqrt(k)`. |
| `SeasonalNaive` | Repeat the last complete cycle. | The first `s` fitted values are null. Errors accumulate by phase, so the scale grows as `sigma × sqrt(ceil(k/s))`. |
| `RandomWalkWithDrift` | Estimate `b = (last − first)/(n − 1)` and forecast `last + k × b`. | Needs two observations. An update reuses the fitted drift and moves the starting point to the latest observation. |
| `WindowAverage` | Average the last `window` values. | The forecast stays flat. The in-sample calculation moves the window through the observed history. |
| `SeasonalWindowAverage` | Average the last `window` observations of each phase. | Needs `s × window` observations. A window of two with a weekly cycle on daily data uses 14 days. |
| `SimpleExponentialSmoothing` | Initialize at the first observation. After observing `y`, set `level = alpha × y + (1 − alpha) × level`. | The future point is the last level. A supplied `alpha` is fixed. |
| `SeasonalExponentialSmoothing` | Fit one smoother per phase on complete cycles aligned to the end of the history. | A partial leading cycle can leave extra null fitted rows. With `alpha=None` each phase can have a different smoothing rate. |

For the last two models, an unset `alpha` triggers a golden-section search
over `[0.01, 0.99]` for the smallest sum of squared one-step errors.
`numerics.rs` stops when the bracket is at most `1e-12` wide or the two
interior evaluations tie. A flat objective can give several equally useful
rates. For seasonal smoothing the variance multiplier at step `k` is
`1 + floor((k − 1)/s) × alpha²` using that phase's rate.

## Holt, Holt-Winters and AutoETS

`ets.rs` represents an exponential smoothing model with an error, a trend
and a seasonal component, in that order. The three letters in
`AutoETS(model="ZZZ")` control the search.

| Letter | Meaning in the search |
| --- | --- |
| `Z` | Search the eligible forms for this component. |
| `N` | Omit trend or seasonality. |
| `A` | Use an additive component. An additive error is the observation minus the one-step forecast. |
| `M` | Use a multiplicative component. A multiplicative error divides the one-step error by the forecast. |

`Holt` specifies additive errors and trend without seasonality.
`HoltWinters` adds additive seasonality when `season > 1`. At each step
the recursion predicts from the previous level, slope and seasonal position,
then updates those states after seeing the observation. `alpha` controls
the level, `beta` the trend, `gamma` the seasonal position and `phi` trend
damping. Supply both `initial_level` and `initial_trend` to fix the starting
line. Leaving them out lets the optimizer estimate it.

The automatic search rules out multiplicative errors on nonpositive data,
multiplicative seasonality with additive errors, and seasonal candidates
with no full cycle plus an additional observation. An unconstrained trend
search considers no trend or additive trend. A multiplicative trend requires
an explicit compatible template. Constant histories normally reduce to
`ANN`. The kernel also rejects fits with too many free parameters for the
available observations.

For each eligible form, `smoothing.rs` runs bounded adaptive Nelder–Mead
over the free rates and initial states. It stops at a simplex cost standard
deviation below `1e-4` or 1,000 iterations. The error likelihood includes
a log-scale adjustment for multiplicative errors. The search keeps the
lowest AICc. Fitted `params` begin with `alpha, beta, gamma, phi` followed
by initialization values. `levels` starts with the final level and slope.

**Damping affects forecasts beyond step one.** With an explicit `phi`, the
slope contribution uses `phi + phi² + … + phiᵏ`. Estimated damping follows
the StatsForecast convention, which repeats the first power at step two.
For example, with `phi = 0.9` the two-step factors are 1.71 and 1.8
respectively. The stored form includes a `d` for a damped trend.

## Autoregression and ARIMA with known values

Three local models can consume numeric known columns. Declare each in the
panel and again in the model's `known` sequence. The order of that sequence
defines the order of `coefficients`. A missing future input prevents a
forecast even when the response history is complete.

```python
import polars as pl
import zukunft as zk

rows = pl.DataFrame(
    {
        "item": ["tea"] * 10,
        "day": range(10),
        "promo": [0, 0, 1, 0, 1, 0, 0, 1, 0, 1],
        "units": [9, 11, 14, 10, 15, 10, 10, 13, None, None],
    }
)
panel = zk.Panel(rows, keys="item", time="day", target="units", freq="1i", known=["promo"]).as_of(7)
model = zk.models.ARIMA(order=(0, 0, 0), known=["promo"], method="ml")
fit = zk.Forecaster({"promo_model": model}).fit(panel, h=2)
slope = fit.state["promo_model"]["coefficients"][0][0]
assert abs(slope - 4.0) < 1e-10
```

The five non-promotion days average 10 units. The three promotion days
average 14. With zero AR, MA and difference orders this model fits an
intercept and the four-unit promotion effect. With serial dependence the
same interpretation requires conditioning on the fitted error process.

### AutoRegressive

`advanced.rs` builds a design matrix with an intercept, target lags and
known regressors. `lags=3` uses all lags from one to three. `lags=[1, 3]`
uses just those two columns. The first `max(lags)` rows provide history
and have no fitted prediction. The kernel solves least squares by singular
value decomposition with a `1e-10` cutoff.

Prediction appends each new point, including its regressor contribution,
to the lag history. A price change today can therefore affect later
forecasts even when future prices return to their previous level.
Impulse responses determine the native forecast variance. Highly collinear
lags can make individual coefficients difficult to interpret.

### ARIMA

`order=(p, d, q)` controls ordinary autoregression, differencing and moving
average terms. `seasonal_order=(P, D, Q)` uses the same operations at lag
`season`. The kernel multiplies the ordinary and seasonal lag polynomials.
It differences the regressors consistently with the target, fits a regression
with ARIMA errors, then restores the integrated forecasts and future
regressor contributions.

| Estimation path | What the kernel does |
| --- | --- |
| `method="css-ml"`, the default | Starts from conditional sums of squares and optimizes the Gaussian likelihood with StatsForecast's initialization and residual degrees of freedom. |
| `method="ml"` | Uses the likelihood of the differenced observations and the maximum-likelihood innovation variance. The effective count after differencing is the variance denominator. |
| Low-order nonseasonal fits | `arima.rs` handles `ml` when `p` and `q` are each at most one, plus the no-AR/no-MA case for either method. It whitens the response and predictors together, solves the regression by SVD, and profiles out the residual scale. One free AR or MA coefficient uses golden-section search. Two use bounded Nelder–Mead from three starts. |
| General and seasonal fits | `sarima.rs` and `sarima/filter.rs` use a Gaussian innovations filter. `sarima/optimize.rs` runs BFGS with finite-difference gradients and a safeguarded line search. For a fixed stationary order, an ordinary least-squares start with zero ARMA terms can rescue a poorly identified intercept near a unit root. |

The filter retains the terminal state and integration anchors. Recursive
prediction carries the uncertainty of innovations forward. An interval
conditions on the future regressors supplied by the caller. It does not
include the uncertainty of an upstream price forecast.

### AutoARIMA

`sarima/search.rs` performs a stepwise search, with a default budget of
94 distinct models. It first removes the linear contribution of known
regressors when selecting differences. A seasonal strength test can add
one seasonal difference. A KPSS level stationarity test can add up to two
ordinary differences.

The search tries initial ARMA, null, autoregressive and moving-average
forms, then visits neighboring orders and eligible constant or drift
choices. It restarts at a strict AICc improvement and rejects invalid roots.
Length and period cap the orders. A smaller `max_models` can end the
search before a better neighbor is visited. A new-history prediction
reuses the selected orders and fitted coefficients.

## Theta and complex exponential smoothing

`theta.rs` combines an exponentially smoothed level with a line. `Theta`
needs at least four observations. With a period of at least four and at
least two cycles, a lag autocorrelation test determines whether to remove
a seasonal cycle first. Positive histories can use multiplicative seasonal
adjustment. A near-zero seasonal divisor triggers additive adjustment.

| `Theta(method=...)` | State label | Trend and curvature |
| --- | --- | --- |
| `"standard"` | `STM` | Fixed regression line and theta of two. |
| `"optimized"` | `OTM` | Fixed line and estimated theta. |
| `"dynamic"` | `DSTM` | Updated line and theta of two. |
| `"dynamic_optimized"` | `DOTM` | Updated line and estimated theta. |

`AutoTheta` compares all four by scaled squared error after the first three
observations. The simplex fits the initial level and smoothing rate, and
theta when free. Native quantiles use 200 deterministic simulated
trajectories. Single-precision rounding at the innovation step follows
the reference simulation.

`AutoCES` in `ces.rs` stores a pair of real numbers for each complex state.
A forward and backward pass initializes a final forward fit. The search
compares nonseasonal (`N`), separate seasonal pairs (`S`), a real seasonal
adjustment (`P`) and full complex seasonal adjustment (`F`). Seasonal
candidates need at least two cycles. Bounded Nelder–Mead estimates the
rates and AICc selects the form. Native intervals with positive residual
scale simulate 5,000 perturbed states. This can cost considerably more
than requesting a point forecast. `intervals.rs` supplies independent
reproducible random streams for Theta and CES.

## Intermittent demand

The four models in `basic.rs` require nonnegative observations. Zero means
an observed period without demand. A missing observation carries different
information and must be handled before fitting. With no positive observations
the forecast is zero.

| Model | Calculation |
| --- | --- |
| `Croston(method="classic")` | Smooth positive sizes and the number of steps between occurrences separately. Divide the smoothed size by the smoothed gap. |
| `Croston(method="sba")` | Multiply the classic estimate by `1 − alpha/2` to adjust for bias. |
| `Croston(method="optimized")` | Search independently for a smoothing rate for sizes and gaps in `[0.1, 0.3]`. Historical prefix fits can be [deferred](kernels.md). |
| `TSB` | Smooth the occurrence indicator every period with `alpha_p`. Update size only on positive periods with `alpha_d`. Multiply probability by size. |
| `ADIDA` | Round the mean gap to a block size, sum complete blocks aligned to the latest observation, smooth the sums and divide by block size. |
| `IMAPA` | Repeat the aggregation and disaggregation at every integer block size from one through the rounded mean gap and average the resulting forecasts. |

With observations `[0, 0, 6, 0, 0]`, classic Croston sees one event of
size six after a three-step gap. It forecasts two per period. TSB continues
to lower the occurrence probability on the two trailing zeros. The native
Gaussian bounds for these models can extend below zero. Consider a
nonnegativity adjustment and measure its effect on held-out coverage.

## Multiple seasonal periods

`MSTL`, `MFLES`, `AutoMFLES`, `TBATS` and `AutoTBATS` accept distinct
periods, for example `season=[24, 168]` on hourly data. The periods here
represent a daily and weekly cycle. They enter different algorithms.

### MSTL

`mstl.rs` sorts periods longer than one. It requires a complete cycle of
each. A local regression smooths each seasonal subseries, removes low
frequencies and updates the trend. Multiple periods use two passes,
restoring a component before updating it. The model fits nonseasonal
`AutoETS(model="ZZN")` to the adjusted history. Each last seasonal
cycle repeats into the future. Forecast intervals come from the adjusted
ETS fit, so they treat the repeated seasonal cycles as fixed.

### MFLES and AutoMFLES

`mfles.rs` works on logged positive seasonal data or centered, scaled
observations. It begins at the median and accepts improvements from
Fourier regression, robust or piecewise trend fits and residual smoothing.
The effective round limit is `min(max_rounds, 7)`. Increasing the option
above seven has no additional effect in this implementation. A very short
or constant history uses its final level.

`AutoMFLES` compares configurations for Fourier weighting, seasonality and
residual smoothing. It averages a symmetric percentage error over up to
two held-out windows of `test_size` observations, six by default. Without
enough history for one window and four earlier points, it uses the first
configuration. The final state retains the configuration, trend, seasonal
pattern and scale. The forecast extrapolates the penalized slope and adds
the repeated seasonal pattern before undoing the internal scaling.

### TBATS and AutoTBATS

`tbats.rs` selects Fourier harmonics in order of increasing period.
A least-squares regression on deviations from a rolling average compares
the fit improvement against a penalty for each pair of sine and cosine
terms. The state transition rotates the seasonal pairs and advances the
level, optional slope and ARMA errors.

`TBATS` uses an undamped trend and, for strictly positive observations,
a Box-Cox transform. `AutoTBATS` compares trend, damped trend and no trend,
with and without an eligible Box-Cox transform. It can add stationary ARMA
errors selected from the residuals. The lowest AIC wins. `tbats/search.rs`
initializes the power using Guerrero's criterion and the fit uses a scaled
simplex search. The core checks admissibility before accepting a candidate.

Each endpoint is calculated on the transformed scale and inverted separately.
Intervals can be asymmetric. When an endpoint lies beyond the Box-Cox
inverse domain, the reference convention retains the transformed value.
Inspect implausible bounds near that boundary. Close objective values and
small differences in elementary functions can also change the selected form.

## ARCH and GARCH

`garch.rs` starts the conditional variance at the population variance of
the input. Each new variance is a positive intercept plus weighted lagged
squared observations and weighted lagged variances. `ARCH(p)` omits the
second set. `GARCH(p, q)` uses `p` squared observations and `q` conditional
variances. The input must be longer than `max(p, q)`.

The Polars extension minimizes a conditional Gaussian negative log
likelihood with SciPy SLSQP. Coefficients start at 0.1 and have a lower
bound of `1e-8`. The sum of the lag coefficients must be at most one.
The Rust core called directly has its own SLSQP implementation. Predictions
with existing parameters rerun the variance recursion.

**The point is a reproducible innovation path.** For compatibility with
StatsForecast the kernel restarts a local NumPy-style random stream at seed
one. It multiplies each standard normal draw by the conditional standard
deviation. Native endpoints use the conditional **variance** as the multiplier
of the normal quantile. This convention matters when interpreting these
values as a risk estimate. Evaluate empirical coverage on your series.

The optimizer estimates gradients numerically. A rounding difference in
one variance calculation can change the next parameter trial. The native
kernel follows the reference wheel's multiplication and summation order.
Tests select a host-specific reference and the matching solver generation.
The [verification report](../development/verification.md) describes the
measured platforms, reference cases and remaining limits.

## How to investigate a disagreement

1. Confirm identical cutoffs, sorted histories, period lengths and known
   columns. Inspect the inputs after any differencing or scaling.
2. Compare `selected` and the number of usable fitted rows. A different
   order, damping convention or initialization changes the whole recursion.
3. Compare one-step fitted values and the innovation scale before looking at
   long horizons. A scale mismatch can leave the point forecasts unchanged.
4. Distinguish native endpoints from [sampled paths and calibrated intervals](prediction.md).
   Record the seed and sample count for simulated comparisons.
5. Evaluate both fits on the same held-out observations. Agreement with a
   reference checks the implementation. Held-out scores measure whether
   that choice works on the data you care about.
