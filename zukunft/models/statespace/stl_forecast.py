"""LOESS seasonal decomposition with ARIMA forecasting."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft import _kernels

from .base import Filtered, Native, Window, integer, orders
from .sarimax import SARIMAX


def _regressors(x: np.ndarray | None, n: int, constant: bool) -> np.ndarray | None:
    # ARIMA uses a regression constant for an undifferenced series.
    if not constant:
        return x
    ones = np.ones((n, 1))
    return ones if x is None else np.column_stack((ones, x))


@frozen(eq=False)
class _Decomposed:
    adjusted: Filtered
    seasonal: np.ndarray
    period: int
    constant: bool

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Repeat the last seasonal cycle on every predicted quantile."""
        regressors = _regressors(x, len(dates), self.constant)
        forecasts = self.adjusted.forecast(dates, regressors, quantiles)
        seasonal = np.resize(self.seasonal[-self.period :], (len(dates), 1))
        return {key: values + seasonal for key, values in forecasts.items()}

    def insample(self) -> np.ndarray:
        """Restore the estimated seasonal component at each training date."""
        return self.adjusted.insample() + self.seasonal[:, None]


@frozen
class STLForecast(Native):
    """Remove STL seasonality, forecast with ARIMA and restore the last seasonal cycle.

    STL uses local regressions to separate the seasonal pattern from the
    trend and remainder. A nonseasonal ARIMA model forecasts the sum of
    the trend and remainder. The final estimated cycle repeats across the
    horizon and shifts both the point forecasts and the requested quantiles.

    Parameters
    ----------
    season
        Seasonal cycle length in steps.
    order
        ARIMA orders for the seasonally adjusted series.
    robust
        Reweight outliers during decomposition.
    known
        Numeric regressors for the ARIMA stage.
    transforms
        Reversible target transforms.
    fit_kwargs
        Set inner_iter and outer_iter for STL, or maxiter and tol for ARIMA.

    Returns
    -------
    STLForecast
        An immutable model specification for a Forecaster.

    References
    ----------
    [Robert B. Cleveland et al. (1990). "STL: A Seasonal-Trend Decomposition
    Procedure Based on Loess"](https://yairmau.com/time-series/seasonality/cleveland-1990-STL.pdf).

    [Rob J. Hyndman and George Athanasopoulos (2021). "Forecasting with
    decomposition"](https://otexts.com/fpp3/forecasting-decomposition.html).
    """

    season: int = field(validator=integer(2))
    order: tuple[int, int, int] = field(default=(1, 0, 0), validator=orders(3), converter=tuple)
    robust: bool = field(default=False, validator=validators.instance_of(bool))

    def __attrs_post_init__(self) -> None:
        """Check supported decomposition and likelihood options."""
        if unknown := self.fit_kwargs.keys() - {"inner_iter", "outer_iter", "maxiter", "tol"}:
            raise ValueError(f"Unknown fit options: {sorted(unknown)}")
        for key, minimum in (("inner_iter", 1), ("outer_iter", 0)):
            value = self.fit_kwargs.get(key, minimum)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{key} requires an integer >= {minimum}")

    def fit_window(self, window: Window, h: int) -> _Decomposed:
        """Fit STL and estimate the ARIMA model on seasonally adjusted observations."""
        options = dict(self.fit_kwargs)
        inner = options.pop("inner_iter", 2 if self.robust else 5)
        outer = options.pop("outer_iter", 15 if self.robust else 0)
        assert isinstance(inner, int) and isinstance(outer, int)
        seasonal = np.asarray(_kernels.stl_seasonal(window.y.tolist(), self.season, inner, outer))
        constant = self.order[1] == 0
        if constant and window.x is not None and np.any(np.ptp(window.x, axis=0) == 0):
            raise ValueError("STLForecast constant term conflicts with a constant regressor")
        x = _regressors(window.x, len(window.time), constant)
        adjusted = Window(window.keys, window.time, window.y - seasonal, x)
        arima = SARIMAX(order=self.order, fit_kwargs=options)
        return _Decomposed(arima.fit_window(adjusted, h), seasonal, self.season, constant)
