"""Estimate a local level, linear trend and seasonal component."""

from __future__ import annotations

from dataclasses import dataclass

from .holt import Holt


@dataclass(frozen=True)
class HoltWinters(Holt):
    """Estimate a local level, linear trend and seasonal component.

    Parameters
    ----------
    alpha
        Level smoothing weight between zero and one.
    beta
        Weight applied to trend innovations.
    phi
        Set a factor for geometric trend damping. None compares damped and
        undamped trends by AICc using the StatsForecast forecast convention.
    gamma
        Weight applied to seasonal innovations.
    initial_level
        Level immediately before the first observation. Set it together with
        initial_trend.
    initial_trend
        Slope before the first observation. Leave both unset to estimate them.
        Initial seasonal effects are estimated in either case.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    HoltWinters
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.HoltWinters(season=12)
    """

    gamma: float | None = None

    def __post_init__(self) -> None:
        """Check the seasonal smoothing weight."""
        super().__post_init__()
        if self.gamma is not None and not 0 <= self.gamma <= 1:
            raise ValueError("gamma must be between 0 and 1")
