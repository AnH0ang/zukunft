"""Fit a separate exponential smoother for each seasonal position."""

from __future__ import annotations

from dataclasses import dataclass

from .simple_exponential_smoothing import SimpleExponentialSmoothing


@dataclass(frozen=True)
class SeasonalExponentialSmoothing(SimpleExponentialSmoothing):
    """Fit a separate exponential smoother for each seasonal position.

    Parameters
    ----------
    alpha
        Smoothing weight. None estimates it by minimizing squared error.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalExponentialSmoothing
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SeasonalExponentialSmoothing(season=12, alpha=0.15)
    """

    _supports_batch = True
    _components = True
