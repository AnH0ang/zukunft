"""Structural time series with local polynomial trends and seasonal states."""

from __future__ import annotations

import numpy as np
from attrs import field, frozen, validators

from .base import StateSpace, System, Window, integer, stationary_covariance
from .sarimax import diffuse_covariance, stationary, unconstrained


@frozen
class _Trend:
    """Level and slope states and their independent disturbances."""

    size: int
    irregular: bool = True
    level: bool = False
    slope: bool = False


_TRENDS = {
    "irregular": _Trend(0),
    "fixed intercept": _Trend(1, irregular=False),
    "deterministic constant": _Trend(1),
    "local level": _Trend(1, level=True),
    "random walk": _Trend(1, irregular=False, level=True),
    "fixed slope": _Trend(2, irregular=False),
    "deterministic trend": _Trend(2),
    "local linear deterministic trend": _Trend(2, level=True),
    "random walk with drift": _Trend(2, irregular=False, level=True),
    "local linear trend": _Trend(2, level=True, slope=True),
    "smooth trend": _Trend(2, slope=True),
    "random trend": _Trend(2, irregular=False, slope=True),
}
_ALIASES = {
    "ntrend": "irregular",
    "dconstant": "deterministic constant",
    "llevel": "local level",
    "rwalk": "random walk",
    "dtrend": "deterministic trend",
    "lldtrend": "local linear deterministic trend",
    "rwdrift": "random walk with drift",
    "lltrend": "local linear trend",
    "strend": "smooth trend",
    "rtrend": "random trend",
}


@frozen
class UnobservedComponents(StateSpace):
    """Estimate a structural time series by Gaussian maximum likelihood.

    A Kalman filter estimates the trend and any seasonal, cyclical or
    autoregressive components from the observations. The model projects
    each component forward and sums them with any known regressor effects.
    The trend, seasonal pattern and cycle have diffuse initial states, while
    the autoregression starts from its stationary distribution. A fixed
    intercept or slope with no stochastic component includes observation noise.

    Parameters
    ----------
    level
        Trend specification. Use "irregular", "fixed intercept", "deterministic
        constant", "local level", "random walk", "fixed slope", "deterministic
        trend", "local linear deterministic trend", "random walk with drift",
        "local linear trend", "smooth trend" or "random trend".
    seasonal
        Optional cycle length in steps. Seasonal effects sum to zero over
        one cycle apart from their innovations.
    stochastic_seasonal
        Allow the seasonal pattern to evolve over time.
    cycle
        Include a sinusoid with estimated frequency.
    autoregressive
        Optional autoregressive order for the irregular component.
    known
        Numeric regressors available throughout the horizon.
    transforms
        Reversible target transforms.
    fit_kwargs
        Optimizer settings such as maxiter and tol.

    Returns
    -------
    UnobservedComponents
        An immutable model specification for a Forecaster.

    References
    ----------
    [Andrew C. Harvey (1989). "Forecasting, Structural Time Series Models
    and the Kalman Filter"](https://doi.org/10.1017/CBO9781107049994).
    """

    level: str = field(default="local level", validator=validators.in_((*_TRENDS, *_ALIASES)))
    seasonal: int | None = field(default=None, validator=validators.optional(integer(2)))
    stochastic_seasonal: bool = field(default=True, validator=validators.instance_of(bool))
    cycle: bool = field(default=False, validator=validators.instance_of(bool))
    autoregressive: int | None = field(default=None, validator=validators.optional(integer(1)))

    @property
    def _trend(self) -> _Trend:
        return _TRENDS[_ALIASES.get(self.level, self.level)]

    @property
    def _diffuse(self) -> int:
        return self._trend.size + (self.seasonal or 1) - 1 + 2 * self.cycle

    def _disturbances(self) -> list[int]:
        # Each independent state innovation contributes one estimated variance.
        trend = self._trend
        indices = []
        if trend.level:
            indices.append(0)
        if trend.slope:
            indices.append(1)
        if self.seasonal and self.stochastic_seasonal:
            indices.append(trend.size)
        if self.autoregressive:
            indices.append(self._diffuse)
        return indices

    def estimate(self, window: Window) -> np.ndarray:
        """Initialize from a deterministic regression and its residuals."""
        from scipy.special import logit

        trend = self._trend
        order = self.autoregressive or 0
        y = window.y
        n = len(y)
        if n <= self._diffuse + order:
            raise ValueError("UnobservedComponents needs more history for the selected components")
        t = np.arange(n)
        x = window.x if window.x is not None else np.empty((n, 0))
        deterministic = np.vander(t, trend.size, increasing=True)
        if self.seasonal:
            # Contrasts give a seasonal pattern with zero sum.
            effects = np.eye(self.seasonal)[t % self.seasonal]
            deterministic = np.column_stack((deterministic, effects[:, 1:] - effects[:, :1]))
        design = np.column_stack((x, deterministic))
        coefficients: np.ndarray = np.linalg.lstsq(design, y, rcond=None)[0]
        errors = y - design @ coefficients
        scale = max(float(np.sqrt(np.mean(errors**2))), 1e-5)
        if trend.level or trend.slope:
            scale = min(scale, max(float(np.std(np.diff(errors))), 1e-5))
        ar = np.empty(0)
        ar_scale = scale
        if order:
            lags = np.lib.stride_tricks.sliding_window_view(errors, order + 1)
            ar_coefficients, residuals, _, _ = np.linalg.lstsq(
                lags[:, :-1][:, ::-1], lags[:, -1], rcond=None
            )
            ar = unconstrained(ar_coefficients)
            # Use the innovation scale after accounting for persistence.
            # Short regressions and white noise starts retain the original scale.
            if residuals.size and ar.any():
                ar_scale = max(float(np.sqrt(residuals[0] / len(lags))), 1e-5)
        states = self._disturbances()
        irregular = trend.irregular or not states
        initial: list[float] = [scale] if irregular else []
        for state in states:
            # Start with small changes to the slope and seasonal pattern
            # when the level itself supplies the observation-to-observation noise.
            if state == self._diffuse:
                initial.append(ar_scale)
            elif not irregular and state == states[0]:
                initial.append(scale)
            elif not irregular or (state == 1 and trend.slope):
                initial.append(0.1 * scale)
            else:
                initial.append(0.4 * scale)
        if self.cycle:
            # Start at the strongest nonzero frequency outside the Nyquist endpoint.
            power = np.abs(np.fft.rfft(errors))
            peak = int(np.argmax(power[1 : (n + 1) // 2])) + 1
            initial.append(float(logit(2 * peak / n)))
        initial.extend(ar)
        initial.extend(coefficients[: x.shape[1]])
        return self.optimize(np.asarray(initial), window)

    def system(
        self, params: np.ndarray, x: np.ndarray | None, start: int, n: int, k: int
    ) -> System:
        """Build the trend, seasonal shift, rotation and lag transitions."""
        from scipy.special import expit

        trend = self._trend
        order = self.autoregressive or 0
        diffuse = self._diffuse
        size = max(1, diffuse + order)
        transition = np.zeros((size, size))
        design = np.zeros((1, size))
        state_cov = np.zeros_like(transition)
        states = self._disturbances()
        irregular = trend.irregular or not states
        obs_cov = np.array([[params[0] ** 2 if irregular else 0.0]])
        end = int(irregular) + len(states)
        covariance = diffuse_covariance(size, float(np.max(params[:end] ** 2)))
        state_cov[states, states] = params[int(irregular) : end] ** 2
        if trend.size:
            design[0, 0] = 1.0
            transition[: trend.size, : trend.size] = np.triu(np.ones((trend.size, trend.size)))
        if self.seasonal:
            i = trend.size
            j = i + self.seasonal - 1
            design[0, i] = 1.0
            transition[i, i:j] = -1.0
            transition[i + 1 : j, i : j - 1] = np.eye(self.seasonal - 2)
        if self.cycle:
            angle = np.pi * expit(params[end])
            sine, cosine = np.sin(angle), np.cos(angle)
            design[0, diffuse - 2] = 1.0
            transition[diffuse - 2 : diffuse, diffuse - 2 : diffuse] = [
                [cosine, sine],
                [-sine, cosine],
            ]
            end += 1
        if order:
            design[0, diffuse] = 1.0
            ar = transition[diffuse:, diffuse:]
            ar[0] = stationary(params[end : end + order])
            ar[1:, :-1] = np.eye(order - 1)
            covariance[diffuse:, diffuse:] = stationary_covariance(
                ar, state_cov[diffuse:, diffuse:]
            )
            end += order
        return System(
            transition,
            design,
            state_cov,
            obs_cov,
            initial_cov=covariance,
            obs_intercept=None if x is None else (x @ params[end:])[:, None],
            burn=diffuse,
        )
