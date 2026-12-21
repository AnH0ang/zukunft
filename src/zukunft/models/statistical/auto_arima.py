"""Select seasonal ARIMA orders through a stepwise search."""

from __future__ import annotations

from dataclasses import dataclass

from .base import BaseRegression


@dataclass(frozen=True)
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

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoARIMA(season=7, known=["price"])
    """

    max_models: int = 94

    def __post_init__(self) -> None:
        """Check the model search limit."""
        super().__post_init__()
        if type(self.max_models) is not int or self.max_models < 1:
            raise ValueError("max_models requires a positive integer")
