"""Fit a separate exponential smoother for each seasonal position."""

from __future__ import annotations

from attrs import frozen

from .simple_exponential_smoothing import SimpleExponentialSmoothing


@frozen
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
    """

    _supports_batch = True
    _components = True
