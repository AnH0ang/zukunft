"""Forecast the sample mean of each training series."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class HistoricAverage(Statistical):
    """Forecast the sample mean of each training series.

    Each observation receives equal weight, regardless of its age or
    seasonal position. The mean stays fixed across the forecast horizon.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    HistoricAverage
        An immutable model specification for a Forecaster.

    References
    ----------
    [Rob J. Hyndman and George Athanasopoulos (2021). "Forecasting: Principles
    and Practice", §5.2, Mean method](https://otexts.com/fpp3/toolbox.html).
    """

    _supports_batch = True
