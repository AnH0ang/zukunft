"""Fit an ARIMA(p, d, q) model with optional seasonal terms and regressors."""

from __future__ import annotations

from dataclasses import dataclass, field

from .base import BaseRegression


@dataclass(frozen=True)
class ARIMA(BaseRegression):
    """Fit an ARIMA(p, d, q) model with optional seasonal terms and regressors.

    Parameters
    ----------
    order
        Three orders for autoregression, differencing and moving average.
    seasonal_order
        The three seasonal orders, using the period given by season.
    method
        The default ``"css-ml"`` uses conditional sums of squares and the
        StatsForecast likelihood convention. Choose ``"ml"`` for a Gaussian
        maximum likelihood fit on differenced observations and the maximum
        likelihood innovation variance used by statsmodels.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.
    known
        Names of numeric regressors available throughout the forecast horizon.

    Returns
    -------
    ARIMA
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.ARIMA(order=(1, 1, 1))
    """

    order: tuple[int, int, int] = (0, 0, 0)
    seasonal_order: tuple[int, int, int] = (0, 0, 0)
    method: str = field(default="css-ml", kw_only=True)

    def __post_init__(self) -> None:
        """Validate the estimation method and normalize the orders."""
        super().__post_init__()
        if self.method not in ("css-ml", "ml"):
            raise ValueError("ARIMA method must be css-ml or ml")
        for name in ("order", "seasonal_order"):
            values = tuple(getattr(self, name))
            if len(values) != 3 or any(type(x) is not int or x < 0 for x in values):
                raise ValueError(f"{name} requires three non-negative integers")
            object.__setattr__(self, name, values)
        if any(self.seasonal_order) and self.season == 1:
            raise ValueError("ARIMA requires season > 1 with a seasonal order")
