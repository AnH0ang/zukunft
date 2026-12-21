"""Search the Box-Cox, trend and damping options of TBATS."""

from __future__ import annotations

from dataclasses import dataclass

from .tbats import TBATS


@dataclass(frozen=True)
class AutoTBATS(TBATS):
    """Search the Box-Cox, trend and damping options of TBATS.

    Parameters
    ----------
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoTBATS
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoTBATS(season=[24, 168])
    """
