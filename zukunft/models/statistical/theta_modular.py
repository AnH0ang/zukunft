"""Forecast theta lines with a separate statistical kernel for each line."""

from __future__ import annotations

from math import isfinite
from typing import Self

import numpy as np
from attrs import converters, field, frozen, validators

from zukunft.models.capabilities import Capabilities
from zukunft.models.window import Window, WindowModel

from .base import Statistical
from .components import FittedComponents, component_inputs, fit_components
from .polynomial_trend import PolynomialTrend
from .simple_exponential_smoothing import SimpleExponentialSmoothing


@frozen
class ThetaModular(WindowModel):
    """Fit separate models to departures from the least-squares trend.

    Each theta line adds a scaled version of the deviations back to the
    fitted linear trend. By default, the model averages a forecast of the
    trend alone with a smoothed forecast of a line that doubles those
    deviations. You can choose a separate forecaster for each line and
    change how the forecasts are combined.

    Parameters
    ----------
    theta_values
        Scale the detrended observations by each coefficient, then add the
        trend back. Zero selects the trend and one selects the original series.
    forecasters
        One statistical model per line, in coefficient order. Defaults to
        polynomial trend at zero and simple exponential smoothing elsewhere.
    aggfunc
        Combine forecasts by "mean", "median", "min" or "max".
    weights
        Optional nonnegative weights for the mean.
    transforms
        Reversible transforms to apply before computing the theta lines.

    Returns
    -------
    ThetaModular
        A local point forecaster supporting conformal calibration.

    References
    ----------
    [Vassilios Assimakopoulos and Konstantinos Nikolopoulos (2000). "The theta model:
    a decomposition approach to forecasting"](https://doi.org/10.1016/S0169-2070(00)00066-2).

    [sktime developers.
    "ThetaModularForecaster"](https://www.sktime.net/models/thetamodularforecaster/).
    """

    theta_values: tuple[float, ...] = field(default=(0.0, 2.0), converter=tuple)
    forecasters: tuple[Statistical, ...] | None = field(
        default=None, converter=converters.optional(tuple)
    )
    aggfunc: str = field(default="mean", validator=validators.in_(("mean", "median", "min", "max")))
    weights: tuple[float, ...] | None = field(default=None, converter=converters.optional(tuple))
    known: tuple[str, ...] = field(default=(), init=False)

    def __attrs_post_init__(self) -> None:
        """Validate one coefficient and, if supplied, weight per model."""
        if not self.theta_values or not all(isfinite(t) for t in self.theta_values):
            raise ValueError("theta_values requires finite coefficients")
        if self.forecasters is not None and len(self.forecasters) != len(self.theta_values):
            raise ValueError("Provide one forecaster per theta line")
        if self.weights is not None and (
            self.aggfunc != "mean"
            or len(self.weights) != len(self.theta_values)
            or any(not isfinite(w) or w < 0 for w in self.weights)
            or sum(self.weights) <= 0
        ):
            raise ValueError("Supply nonnegative weights with a positive total for the mean")
        object.__setattr__(self, "known", component_inputs(self._models()))

    def _models(self) -> tuple[Statistical, ...]:
        return self.forecasters or tuple(
            PolynomialTrend() if theta == 0 else SimpleExponentialSmoothing()
            for theta in self.theta_values
        )

    @property
    def capabilities(self) -> Capabilities:
        """Report known inputs from the selected component models."""
        return super().capabilities.replace(known=bool(self.known), quantiles=False)

    def bind(self, freq: str) -> Self:
        """Resolve component durations using the panel frequency."""
        return self.replace(forecasters=tuple(model.bind(freq) for model in self._models()))

    def fit_window(self, window: Window, h: int) -> FittedComponents:
        """Compute the common trend once and fit each rescaled series."""
        if len(window.y) < 2:
            raise ValueError("ThetaModular needs at least two observations")
        t = np.arange(len(window.y)) - (len(window.y) - 1) / 2
        trend = window.y.mean() + t * (t @ window.y) / (t @ t)
        lines = (trend + theta * (window.y - trend) for theta in self.theta_values)
        return fit_components(window, self._models(), lines, self.aggfunc, self.weights)
