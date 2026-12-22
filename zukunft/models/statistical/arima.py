"""Fit an ARIMA(p, d, q) model with optional seasonal terms and regressors."""

from __future__ import annotations

from attrs import Attribute, field, frozen, validators

from .base import BaseRegression


@frozen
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

    order: tuple[int, int, int] = field(default=(0, 0, 0), converter=tuple)
    seasonal_order: tuple[int, int, int] = field(default=(0, 0, 0), converter=tuple)
    method: str = field(default="css-ml", kw_only=True, validator=validators.in_(("css-ml", "ml")))

    @order.validator
    @seasonal_order.validator
    def _validate_order(
        self, attribute: Attribute[tuple[int, int, int]], values: tuple[int, ...]
    ) -> None:
        if len(values) != 3 or any(type(x) is not int or x < 0 for x in values):
            raise ValueError(f"{attribute.name} requires three non-negative integers")

    def __attrs_post_init__(self) -> None:
        """Check that the seasonal terms have a period."""
        if any(self.seasonal_order) and self.season == 1:
            raise ValueError("ARIMA requires season > 1 with a seasonal order")
