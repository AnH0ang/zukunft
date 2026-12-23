"""LOESS seasonal decomposition with ARIMA forecasting."""

from __future__ import annotations

from types import ModuleType

from attrs import field, frozen

from .base import Window
from .statsmodels import StatsModels, integer, orders


@frozen
class STLForecast(StatsModels):
    """Remove STL seasonality, forecast with ARIMA and restore the last seasonal cycle.

    Parameters
    ----------
    season
        Seasonal cycle length in steps.
    order
        ARIMA orders for the seasonally adjusted series.
    robust
        Use robustness weights during decomposition.
    known
        Numeric regressors for the ARIMA stage.
    transforms
        Reversible target transforms.
    fit_kwargs
        Options for statsmodels STLForecast.fit.

    Returns
    -------
    STLForecast
        An immutable model specification for a Forecaster.
    """

    season: int = field(validator=integer(2))
    order: tuple[int, int, int] = field(default=(1, 0, 0), validator=orders(3), converter=tuple)
    robust: bool = False
    _state_space = False

    def parameters(self, tsa: ModuleType, window: Window) -> dict[str, object]:
        """Configure the decomposition and ARIMA stage."""
        return dict(
            model=tsa.ARIMA,
            model_kwargs=dict(order=self.order, exog=window.x),
            period=self.season,
            robust=self.robust,
        )
