"""Aggregate intermittent demand into buckets before smoothing."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class ADIDA(Statistical):
    """Aggregate intermittent demand into buckets before smoothing.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    ADIDA
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.ADIDA()
    """
