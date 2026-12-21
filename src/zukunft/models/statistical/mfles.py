"""Boost trend, seasonality and residual smoothers in multiple rounds."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class MFLES(Statistical):
    """Boost trend, seasonality and residual smoothers in multiple rounds.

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

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.MFLES(season=[7, 30], max_rounds=20)
    """

    max_rounds: int = 50

    _components = True
    _multiple_seasons = True

    def __post_init__(self) -> None:
        """Check the number of rounds."""
        super().__post_init__()
        if type(self.max_rounds) is not int or self.max_rounds < 1:
            raise ValueError("max_rounds requires a positive integer")
