"""Fit trigonometric seasonality with an exponential smoothing state space."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class TBATS(Statistical):
    """Fit trigonometric seasonality with an exponential smoothing state space.

    Parameters
    ----------
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    TBATS
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.TBATS(season=[7, 365])
    """

    _components = True
    _multiple_seasons = True
