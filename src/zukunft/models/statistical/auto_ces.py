"""Select a complex exponential smoother for the observed series."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class AutoCES(Statistical):
    """Select a complex exponential smoother for the observed series.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoCES
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoCES(season=4)
    """

    _components = True
