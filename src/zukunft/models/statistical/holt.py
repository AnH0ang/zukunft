"""Estimate a local level and linear trend with optional damping."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite

from .simple_exponential_smoothing import SimpleExponentialSmoothing


@dataclass(frozen=True)
class Holt(SimpleExponentialSmoothing):
    """Estimate a local level and linear trend with optional damping.

    Parameters
    ----------
    alpha
        Level smoothing weight between zero and one.
    beta
        Weight applied to trend innovations.
    phi
        Set a factor for geometric trend damping. None compares damped and
        undamped trends by AICc using the StatsForecast forecast convention.
    initial_level
        Level immediately before the first observation. Set it together with
        initial_trend.
    initial_trend
        Slope before the first observation. Leave both unset to estimate the initial
        state.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Holt
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Holt(alpha=0.35, beta=0.1)
    """

    beta: float | None = None
    phi: float | None = None
    initial_level: float | None = field(default=None, kw_only=True)
    initial_trend: float | None = field(default=None, kw_only=True)

    _components = True

    def __post_init__(self) -> None:
        """Check trend smoothing, damping and initial values."""
        super().__post_init__()
        if self.beta is not None and not 0 <= self.beta <= 1:
            raise ValueError("beta must be between 0 and 1")
        if self.phi is not None and not 0 <= self.phi <= 1:
            raise ValueError("phi must be between 0 and 1")
        if (self.initial_level is None) != (self.initial_trend is None):
            raise ValueError("set both initial_level and initial_trend or leave both unset")
        for value in (self.initial_level, self.initial_trend):
            if value is not None and not isfinite(value):
                raise ValueError("initial_level and initial_trend must be finite")
