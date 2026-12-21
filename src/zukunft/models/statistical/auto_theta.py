"""Select the theta variant with the smallest one-step error."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class AutoTheta(Statistical):
    """Select the theta variant with the smallest one-step error.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoTheta
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoTheta(season=12)
    """
