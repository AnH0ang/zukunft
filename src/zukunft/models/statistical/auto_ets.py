"""Select an exponential smoothing state-space model by AICc."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class AutoETS(Statistical):
    """Select an exponential smoothing state-space model by AICc.

    Parameters
    ----------
    model
        ETS error, trend and seasonal specification. ZZZ searches candidates.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoETS
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoETS(season=7)
    """

    model: str = "ZZZ"

    _components = True
