"""Boost trend, seasonality and residual smoothers in multiple rounds."""

from __future__ import annotations

from attrs import field, frozen

from .base import Statistical
from .parameters import positive_integer


@frozen
class MFLES(Statistical):
    """Boost trend, seasonality and residual smoothers in multiple rounds.

    Starting from the median, MFLES fits Fourier terms, trend lines and
    moving averages to the remaining errors. It keeps an update only when
    it reduces squared error. Forecasts extend the fitted trend and repeat
    the estimated seasonal pattern.

    Parameters
    ----------
    max_rounds
        Maximum number of boosting rounds.
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    MFLES
        An immutable model specification for a Forecaster.

    References
    ----------
    [Tyler Blume (2024). "MFLES"](https://github.com/tblume1992/MFLES).
    """

    max_rounds: int = field(default=50, validator=positive_integer)

    _components = True
    _multiple_seasons = True
