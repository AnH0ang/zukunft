"""Average intermittent demand forecasts over multiple aggregation levels."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class IMAPA(Statistical):
    """Average intermittent demand forecasts over multiple aggregation levels.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    IMAPA
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.IMAPA()
    """
