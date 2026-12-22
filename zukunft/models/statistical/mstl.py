"""Decompose multiple seasonal cycles by LOESS and forecast the adjusted series."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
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
    """

    _components = True
    _multiple_seasons = True
