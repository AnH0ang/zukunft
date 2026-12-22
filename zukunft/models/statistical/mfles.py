"""Boost trend, seasonality and residual smoothers in multiple rounds."""

from __future__ import annotations

from attrs import field, frozen

from .base import Statistical
from .parameters import positive_integer


@frozen
class MFLES(Statistical):
    """Boost trend, seasonality and residual smoothers in multiple rounds.

    Parameters
    ----------
    max_rounds
        Maximum number of boosting rounds.
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    MFLES
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.MFLES(season=[7, 30], max_rounds=20)
    """

    max_rounds: int = field(default=50, validator=positive_integer)

    _components = True
    _multiple_seasons = True
