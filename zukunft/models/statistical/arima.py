"""Fit an ARIMA(p, d, q) model with optional seasonal terms and regressors."""

from __future__ import annotations

from attrs import Attribute, field, frozen, validators

from .base import BaseRegression


@frozen
class ARIMA(BaseRegression):
    """Fit an ARIMA model with fixed orders and optional seasonal terms and regressors.

    ARIMA(p, d, q) differences the series `d` times, then predicts the next
    value from `p` past values and `q` past forecast errors. Seasonal terms
    apply the same operations at multiples of the seasonal period. With known
    regressors, ARIMA models the regression errors. Forecasting reverses the
    differencing and adds back the regression contribution.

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

    References
    ----------
    [George E. P. Box et al. (2008). "Time Series Analysis: Forecasting and
    Control"](https://doi.org/10.1002/9781118619193).

    [Rob J. Hyndman and Yeasmin Khandakar (2008). "Automatic Time Series
    Forecasting: The forecast Package for R"](https://www.jstatsoft.org/article/view/v027i03).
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
