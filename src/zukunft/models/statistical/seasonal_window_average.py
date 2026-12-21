"""Average the last window complete seasons by seasonal position."""

from __future__ import annotations

from dataclasses import dataclass

from .window_average import WindowAverage


@dataclass(frozen=True)
class SeasonalWindowAverage(WindowAverage):
    """Average the last window complete seasons by seasonal position.

    Parameters
    ----------
    window
        Number of recent cycles contributing to each seasonal average.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalWindowAverage
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SeasonalWindowAverage(window=3, season=7)
    """

    _supports_batch = True
    _components = True
