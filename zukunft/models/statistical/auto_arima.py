"""Select seasonal ARIMA orders through a stepwise search."""

from __future__ import annotations

from attrs import field, frozen

from .base import BaseRegression
from .parameters import positive_integer


@frozen
class AutoARIMA(BaseRegression):
    """Select seasonal ARIMA orders through a stepwise search.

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
    """

    max_models: int = field(default=94, validator=positive_integer)
