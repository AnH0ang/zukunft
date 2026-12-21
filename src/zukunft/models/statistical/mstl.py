"""Decompose multiple seasonal cycles by LOESS and forecast the adjusted series."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class MSTL(Statistical):
    """Decompose multiple seasonal cycles by LOESS and forecast the adjusted series.

    Parameters
    ----------
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    MSTL
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.MSTL(season=[24, 168])
    """

    _components = True
    _multiple_seasons = True
