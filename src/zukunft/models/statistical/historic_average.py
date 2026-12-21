"""Forecast the sample mean of each training series."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class HistoricAverage(Statistical):
    """Forecast the sample mean of each training series.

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

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.HistoricAverage()
    """

    _supports_batch = True
