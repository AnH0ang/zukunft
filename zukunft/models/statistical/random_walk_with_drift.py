"""Extrapolate the last observation with the mean historical increment."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class RandomWalkWithDrift(Statistical):
    """Extrapolate the last observation with the mean historical increment.

    The drift is the change from the first to the last observation divided
    by the number of steps between them. The forecast adds one drift
    increment per step, extending the line through those two observations.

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

    References
    ----------
    [Rob J. Hyndman and George Athanasopoulos (2021). "Forecasting: Principles
    and Practice", §5.2, Drift method](https://otexts.com/fpp3/toolbox.html).
    """

    _supports_batch = True
