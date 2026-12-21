"""Extrapolate the last observation with the mean historical increment."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class RandomWalkWithDrift(Statistical):
    """Extrapolate the last observation with the mean historical increment.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    RandomWalkWithDrift
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.RandomWalkWithDrift()
    """

    _supports_batch = True
