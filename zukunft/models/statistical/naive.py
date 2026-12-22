"""Repeat the most recent target observation."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class Naive(Statistical):
    """Repeat the most recent target observation.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Naive
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Naive()
    """

    _supports_batch = True
