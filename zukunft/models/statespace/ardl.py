"""Autoregressive distributed lag regression."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft import _kernels

from .base import Native, Window, integer, intervals


@frozen(eq=False)
class _Regression:
    model: ARDL
    window: Window
    coefficients: list[float]
    fitted: list[float]
    sigma: float

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Forecast with regressor lags spanning the training cutoff."""
        spec = self.model
        regressors = (
            [] if x is None or self.window.x is None else np.vstack((self.window.x, x)).tolist()
        )
        mean, scale = _kernels.ardl_predict(
            self.coefficients,
            self.window.y.tolist(),
            regressors,
            spec.lags,
            spec.order,
            spec.trend,
            spec.causal,
            len(dates),
        )
        return intervals(np.asarray(mean), self.sigma * np.asarray(scale), quantiles)

    def insample(self) -> np.ndarray:
        """Return one-step predictions with missing values for the initial lags."""
        return np.asarray(self.fitted)


@frozen
class ARDL(Native):
    """Regress the target on its own lags and distributed lags of known inputs.

    Conditional least squares estimates a separate coefficient for each
    lag, so an input can affect the target over several periods. At each
    step the model takes regressor values from the history or known future
    inputs and uses earlier forecasts for target lags beyond the cutoff.

    Parameters
    ----------
    lags
        Maximum target lag.
    order
        Maximum lag of each selected known regressor.
    trend
        Choose "n", "c", "ct" or "ctt" for no trend, a constant,
        linear or quadratic time trend.
    causal
        Omit the contemporaneous regressor values.
    known
        Numeric regressors available throughout the horizon.
    transforms
        Reversible target transforms.
    fit_kwargs
        Leave empty for conditional least squares.

    Returns
    -------
    ARDL
        An immutable model specification for a Forecaster.

    References
    ----------
    [M. Hashem Pesaran and Yongcheol Shin (1999). "An Autoregressive
    Distributed-Lag Modelling Approach to
    Cointegration Analysis"](https://doi.org/10.1017/CCOL521633230.011).
    """

    lags: int = field(default=1, validator=integer(0))
    order: int = field(default=0, validator=integer(0))
    trend: str = field(default="c", validator=validators.in_(("n", "c", "ct", "ctt")))
    causal: bool = field(default=False, validator=validators.instance_of(bool))

    def __attrs_post_init__(self) -> None:
        """Ensure distributed lag settings have regressors to operate on."""
        if self.causal and not self.order:
            raise ValueError("Causal ARDL requires order >= 1")
        if self.order and not self.known:
            raise ValueError("ARDL with distributed lags requires known regressors")
        if self.fit_kwargs:
            raise ValueError("ARDL uses conditional least squares and accepts no fit options")

    def fit_window(self, window: Window, h: int) -> _Regression:
        """Estimate one series from the rows with complete lags."""
        coefficients, fitted, sigma = _kernels.ardl_fit(
            window.y.tolist(),
            [] if window.x is None else window.x.tolist(),
            self.lags,
            self.order,
            self.trend,
            self.causal,
        )
        return _Regression(self, window, coefficients, fitted, sigma)
