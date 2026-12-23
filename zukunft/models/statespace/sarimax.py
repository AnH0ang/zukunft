"""Multiplicative seasonal ARIMA with regression and observation noise."""

from __future__ import annotations

import numpy as np
from attrs import field, frozen, validators

from .base import StateSpace, System, Window, orders, stationary_covariance


def diffuse_covariance(size: int, variance: float) -> np.ndarray:
    """Keep initial uncertainty large without losing small innovations to rounding."""
    return np.eye(size) * min(1e6, 1e9 * variance)


def stationary(raw: np.ndarray) -> np.ndarray:
    """Map unconstrained partial correlations to stationary AR coefficients."""
    coefficients = np.empty_like(raw)
    for lag, partial in enumerate(-raw / np.hypot(raw, 1.0)):
        coefficients[:lag] -= partial * coefficients[:lag][::-1]
        coefficients[lag] = partial
    return coefficients


def unconstrained(coefficients: np.ndarray) -> np.ndarray:
    """Undo the AR recursion, using a white noise start for unstable estimates."""
    partial = coefficients.copy()
    for lag in reversed(range(len(partial))):
        value = partial[lag]
        if abs(value) >= 1:
            return np.zeros_like(coefficients)
        partial[:lag] = (partial[:lag] + value * partial[:lag][::-1]) / (1 - value**2)
    return -partial / np.sqrt(1 - partial**2)


def _multiply(regular: np.ndarray, seasonal: np.ndarray, period: int) -> np.ndarray:
    # Each input contains polynomial terms after the leading one.
    polynomial = np.zeros(1 + period * len(seasonal))
    polynomial[0] = 1
    if len(seasonal):
        polynomial[period::period] = seasonal
    result: np.ndarray = np.convolve(np.r_[1.0, regular], polynomial)
    return result


def _lags(y: np.ndarray, order: int, period: int) -> np.ndarray:
    return np.column_stack([np.roll(y, lag * period) for lag in range(1, order + 1)])


def _initial(
    y: np.ndarray, terms: np.ndarray, p: int, q: int, period: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    # Approximate the innovations with a longer AR fit before regressing on
    # their lags. Only use rows with complete history in each regression.
    n = len(y)
    cols = [terms]
    start = p * period
    if p:
        cols.append(_lags(y, p, period))
    if q:
        width = min(2 * q * period, n // 3)
        if width:
            history = _lags(y, width, 1)[width:]
            innovations = np.zeros(n)
            estimates: np.ndarray = np.linalg.lstsq(history, y[width:], rcond=None)[0]
            innovations[width:] = y[width:] - history @ estimates
        else:
            innovations = y
        start = max(start, width + q * period)
        cols.append(_lags(innovations, q, period))
    design = np.column_stack(cols)[start:]
    if len(design) > design.shape[1]:
        weights: np.ndarray = np.linalg.lstsq(design, y[start:], rcond=None)[0]
        residuals: np.ndarray = y[start:] - design @ weights
    else:
        weights = np.zeros(design.shape[1])
        residuals = y
    t = terms.shape[1]
    scale = max(float(np.sqrt(np.mean(residuals**2))), 1e-5)
    return weights[:t], weights[t : t + p], weights[t + p :], scale


@frozen
class SARIMAX(StateSpace):
    """Fit a seasonal ARIMA model with regression using the Kalman likelihood.

    Regressors enter the observed series before differencing. The model
    predicts the differenced residual from trend terms, earlier residuals
    and past innovations at regular and seasonal lags. The Kalman filter
    tracks the integration steps so forecasts remain on the input scale.

    Parameters
    ----------
    order
        Nonseasonal autoregressive, differencing and moving average orders.
    seasonal_order
        Seasonal orders followed by the cycle length in steps.
    trend
        Use no trend (None or "n"), an intercept ("c"), linear time ("t")
        or both terms ("ct").
    measurement_error
        Estimate a separate observation noise variance.
    enforce_stationarity, enforce_invertibility
        Constrain autoregressive and moving average parameters during fitting.
    known
        Numeric regressors available throughout the horizon.
    transforms
        Reversible target transforms.
    fit_kwargs
        Optimizer settings such as maxiter and tol.

    Returns
    -------
    SARIMAX
        An immutable model specification for a Forecaster.

    References
    ----------
    [Chad Fulton (2017). "Estimating time series models by state space methods
    in Python: Statsmodels"](https://www.chadfulton.com/files/fulton_statsmodels_2017_v1.pdf).
    """

    order: tuple[int, int, int] = field(default=(1, 0, 0), converter=tuple, validator=orders(3))
    seasonal_order: tuple[int, int, int, int] = field(
        default=(0, 0, 0, 0), converter=tuple, validator=orders(4)
    )
    trend: str | None = field(default=None, validator=validators.in_((None, "n", "c", "t", "ct")))
    measurement_error: bool = field(default=False, validator=validators.instance_of(bool))
    enforce_stationarity: bool = field(default=True, validator=validators.instance_of(bool))
    enforce_invertibility: bool = field(default=True, validator=validators.instance_of(bool))

    def __attrs_post_init__(self) -> None:
        """Check period and exclude repeated lags."""
        p, _, q = self.order
        ar, _, ma, period = self.seasonal_order
        if period == 1 or (not period and any(self.seasonal_order[:3])):
            raise ValueError("SARIMAX needs a period of at least two for seasonal terms")
        if (ar and p >= period) or (ma and q >= period):
            raise ValueError("SARIMAX requires distinct seasonal and nonseasonal lags")

    def estimate(self, window: Window) -> np.ndarray:
        """Use conditional regressions to initialize maximum likelihood."""
        p, d, q = self.order
        sp, sd, sq, period = self.seasonal_order
        n = len(window.y) - d - sd * period
        if n <= max(p + sp * period, q + sq * period):
            raise ValueError("SARIMAX needs more observations after differencing")
        data = np.column_stack((window.y, window.x)) if window.x is not None else window.y[:, None]
        if "c" in (self.trend or "") and np.any(np.ptp(data[:, 1:], axis=0) == 0):
            raise ValueError("SARIMAX constant trend conflicts with a constant regressor")
        for _ in range(sd):
            data = data[period:] - data[:-period]
        data = np.diff(data, n=d, axis=0)
        y, x = data[:, 0], data[:, 1:]
        beta: np.ndarray = np.linalg.lstsq(x, y, rcond=None)[0]
        y = y - x @ beta
        trend = self.trend or "n"
        terms = np.ones((n, int("c" in trend) + int("t" in trend)))
        if "t" in trend:
            terms[:, -1] = np.arange(1, n + 1)
        coefficients, ar, ma, scale = _initial(y, terms, p, q, 1)
        if sp or sq:
            _, sar, sma, seasonal_scale = _initial(y, terms[:, :0], sp, sq, period)
            if not (p or q or terms.shape[1]):
                scale = seasonal_scale
        else:
            sar = sma = np.empty(0)
        if self.enforce_stationarity:
            ar, sar = unconstrained(ar), unconstrained(sar)
        if self.enforce_invertibility:
            ma, sma = unconstrained(-ma), unconstrained(-sma)
        noise = [1.0, scale] if self.measurement_error else [scale]
        initial = np.concatenate((coefficients, beta, ar, ma, sar, sma, noise))
        # With only integration and white noise, the Gaussian estimate is
        # the RMS of the differenced observations. It also covers a flat
        # series, for which the likelihood has no interior maximum.
        if len(initial) == 1 and self.enforce_stationarity and not self.fit_kwargs:
            return initial
        return self.optimize(initial, window)

    def system(
        self, params: np.ndarray, x: np.ndarray | None, start: int, n: int, k: int
    ) -> System:
        """Construct the integrated state and the stationary ARMA block."""
        p, d, q = self.order
        sp, sd, sq, period = self.seasonal_order
        trend = self.trend or "n"
        sizes = [
            int("c" in trend) + int("t" in trend),
            0 if x is None else x.shape[1],
            p,
            q,
            sp,
            sq,
        ]
        terms, beta, ar, ma, sar, sma, noise = np.split(params, np.cumsum(sizes))
        if self.enforce_stationarity:
            ar, sar = stationary(ar), stationary(sar)
        if self.enforce_invertibility:
            ma, sma = -stationary(ma), -stationary(sma)
        phi = -_multiply(-ar, -sar, period)[1:]
        theta = _multiply(ma, sma, period)
        width = max(len(phi), len(theta))
        offset = d + sd * period
        size = offset + width
        transition = np.zeros((size, size))
        design = np.zeros((1, size))
        design[0, :d] = 1
        design[0, offset] = 1
        if sd:
            design[0, d + period - 1 : offset : period] = 1
            for i in range(d, offset, period):
                transition[i, i:] = design[0, i:]
                transition[i + 1 : i + period, i : i + period - 1] = np.eye(period - 1)
        if d:
            transition[:d] = np.triu(np.broadcast_to(design, (d, size)))

        # The companion matrix acts on the transposed AR lag polynomial.
        block = transition[offset:, offset:]
        block[:, 1:] = np.eye(width, width - 1)
        block[: len(phi), 0] = phi
        loading = np.zeros(size)
        loading[offset : offset + len(theta)] = theta
        state_cov = np.outer(loading, loading) * noise[-1] ** 2
        obs_cov = np.array([[noise[0] ** 2 if self.measurement_error else 0.0]])
        mean = np.zeros(size)
        covariance = diffuse_covariance(size, float(np.max(noise**2)))
        burn = size
        if self.enforce_stationarity:
            burn = offset
            covariance[offset:, offset:] = stationary_covariance(block, state_cov[offset:, offset:])
        intercept = None
        if len(terms):
            constant = terms[0] if "c" in trend else 0.0
            slope = terms[-1] if "t" in trend else 0.0
            intercept = np.zeros((n, size))
            intercept[:, offset] = constant + slope * np.arange(start, start + n)
            if start == 0:
                # The first prior uses the stationary expectation at time one.
                intercept[0, offset] = 0.0
                if self.enforce_stationarity:
                    mean[offset] = constant + slope
                    mean[offset:] = np.linalg.solve(np.eye(width) - block, mean[offset:])
        return System(
            transition,
            design,
            state_cov,
            obs_cov,
            initial_state=mean,
            initial_cov=covariance,
            state_intercept=intercept,
            obs_intercept=None if x is None else (x @ beta)[:, None],
            burn=burn,
        )
