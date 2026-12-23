"""Repeat the most recent target observation."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class Naive(Statistical):
    """Repeat the most recent target observation.

    This is the point forecast for a random walk with zero drift. Each
    future change has an expected value of zero, so every step has the
    same forecast even as uncertainty grows.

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

    References
    ----------
    [Rob J. Hyndman and George Athanasopoulos (2021). "Forecasting: Principles
    and Practice", §5.2, Naïve method](https://otexts.com/fpp3/toolbox.html).
    """

    _supports_batch = True
