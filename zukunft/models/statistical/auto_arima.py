"""Select seasonal ARIMA orders through a stepwise search."""

from __future__ import annotations

from attrs import field, frozen

from .base import BaseRegression
from .parameters import positive_integer


@frozen
class AutoARIMA(BaseRegression):
    """Select seasonal ARIMA orders through a stepwise search.

    Seasonal strength determines whether to take a seasonal difference.
    The KPSS stationarity test guides ordinary differencing. The search
    then varies the autoregressive and moving-average orders, keeping changes
    that lower the corrected Akaike information criterion (AICc). The selected
    model forecasts from past values and errors and reverses the differencing.

    Parameters
    ----------
    max_models
        Limit on the number of candidate models in the order search.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.
    known
        Names of numeric regressors available throughout the forecast horizon.

    Returns
    -------
    AutoARIMA
        An immutable model specification for a Forecaster.

    References
    ----------
    [Rob J. Hyndman and Yeasmin Khandakar (2008). "Automatic Time Series
    Forecasting: The forecast Package for R"](https://www.jstatsoft.org/article/view/v027i03).
    """

    max_models: int = field(default=94, validator=positive_integer)
