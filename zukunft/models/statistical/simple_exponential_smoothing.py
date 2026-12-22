"""Exponential smoothing with fixed or least-squares estimated alpha."""

from __future__ import annotations

from attrs import field, frozen

from .base import Statistical
from .parameters import smoothing_weight


@frozen
class SimpleExponentialSmoothing(Statistical):
    """Exponential smoothing with fixed or least-squares estimated alpha.

    Parameters
    ----------
    alpha
        Smoothing weight. None estimates it by minimizing squared error.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SimpleExponentialSmoothing
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SimpleExponentialSmoothing(alpha=0.25)
    """

    alpha: float | None = field(default=None, validator=smoothing_weight)

    _supports_batch = True
