"""Seasonal ARIMA with exogenous regressors and a state-space likelihood."""

from __future__ import annotations

from types import ModuleType

from attrs import field, frozen

from .base import Window
from .statsmodels import StatsModels, orders


@frozen
class SARIMAX(StatsModels):
    """Fit a statsmodels SARIMAX model separately to each series.

    Parameters
    ----------
    order
        Nonseasonal autoregressive, differencing and moving average orders.
    seasonal_order
        Seasonal orders followed by the cycle length in steps.
    trend
        Deterministic terms, for example "c" for a constant or "ct" for a linear trend.
    measurement_error
        Include observation noise.
    enforce_stationarity, enforce_invertibility
        Constrain autoregressive and moving average parameters during fitting.
    known
        Numeric regressors available throughout the horizon.
    transforms
        Reversible target transforms.
    fit_kwargs
        Options for statsmodels fit, such as maxiter.

    Returns
    -------
    SARIMAX
        An immutable model specification for a Forecaster.
    """

    order: tuple[int, int, int] = field(default=(1, 0, 0), converter=tuple, validator=orders(3))
    seasonal_order: tuple[int, int, int, int] = field(
        default=(0, 0, 0, 0), converter=tuple, validator=orders(4)
    )
    trend: str | None = None
    measurement_error: bool = False
    enforce_stationarity: bool = True
    enforce_invertibility: bool = True

    def __attrs_post_init__(self) -> None:
        """Require a seasonal period for seasonal orders."""
        if self.seasonal_order[3] == 1 or (
            any(self.seasonal_order[:3]) and not self.seasonal_order[3]
        ):
            raise ValueError("SARIMAX needs a period of at least two for seasonal terms")

    def parameters(self, tsa: ModuleType, window: Window) -> dict[str, object]:
        """Resolve model orders and the training regressors."""
        return dict(
            order=self.order,
            seasonal_order=self.seasonal_order,
            trend=self.trend,
            measurement_error=self.measurement_error,
            exog=window.x,
            enforce_stationarity=self.enforce_stationarity,
            enforce_invertibility=self.enforce_invertibility,
        )
