"""Use all observations from the same seasonal position."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class SeasonalAverage(Statistical):
    """Forecast each seasonal position with its historical mean.

    All observations contribute, including those in a partial cycle.
    Native intervals pool the residual variance across seasonal positions
    and account for the number of observations in each mean.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalAverage
        An immutable model specification for a Forecaster.
    """

    _supports_batch = True
    _components = True
