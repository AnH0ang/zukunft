"""Decompose multiple seasonal cycles by LOESS and forecast the adjusted series."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class MSTL(Statistical):
    """Decompose multiple seasonal cycles by LOESS and forecast the adjusted series.

    MSTL estimates each seasonal pattern in turn with local regression,
    removing the other patterns before each update. This implementation
    fits a nonseasonal AutoETS model to the adjusted series and adds back
    the most recent cycle of each pattern, repeating it across the horizon.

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

    References
    ----------
    [Kasun Bandara et al. (2021). "MSTL: A Seasonal-Trend Decomposition Algorithm for Time
    Series with Multiple Seasonal Patterns"](https://arxiv.org/abs/2107.13462).
    """

    _components = True
    _multiple_seasons = True
