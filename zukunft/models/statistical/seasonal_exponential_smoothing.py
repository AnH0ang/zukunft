"""Fit a separate exponential smoother for each seasonal position."""

from __future__ import annotations

from attrs import frozen

from .simple_exponential_smoothing import SimpleExponentialSmoothing


@frozen
class SeasonalExponentialSmoothing(SimpleExponentialSmoothing):
    """Fit a separate exponential smoother for each seasonal position.

    The model works with complete cycles ending at the forecast cutoff.
    It groups values one season apart and updates a level for each group
    in time order. It estimates a separate smoothing weight per group
    unless you supply `alpha`. The final levels repeat in seasonal order.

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

    References
    ----------
    [Nixtla. "SeasonalExponentialSmoothing" in the StatsForecast
    API](https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#seasonalexponentialsmoothing).
    """

    _supports_batch = True
    _components = True
