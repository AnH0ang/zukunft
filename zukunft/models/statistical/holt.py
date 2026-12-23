"""Estimate a local level and linear trend with optional damping."""

from __future__ import annotations

from math import isfinite

from attrs import field, frozen, validators

from .parameters import smoothing_weight
from .simple_exponential_smoothing import SimpleExponentialSmoothing


@frozen
class Holt(SimpleExponentialSmoothing):
    """Estimate a local level and linear trend with optional damping.

    Each observation updates both the estimated level and its slope using
    the one-step forecast error. Forecasts extend the final level along
    that slope. Damping reduces the contribution of the slope at each
    successive step.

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
    error_type
        Use ``"A"`` for additive errors or ``"M"`` for multiplicative errors
        on a strictly positive series.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Holt
        An immutable model specification for a Forecaster.

    References
    ----------
    [Charles C. Holt (1957, reprinted 2004). "Forecasting seasonals and trends by
    exponentially weighted moving averages"](https://doi.org/10.1016/j.ijforecast.2003.09.015).

    [Everette S. Gardner Jr. and Ed McKenzie (1985). "Forecasting Trends in Time
    Series"](https://doi.org/10.1287/mnsc.31.10.1237).
    """

    beta: float | None = field(default=None, validator=smoothing_weight)
    phi: float | None = field(default=None, validator=smoothing_weight)
    initial_level: float | None = field(default=None, kw_only=True)
    initial_trend: float | None = field(default=None, kw_only=True)
    error_type: str = field(default="A", kw_only=True, validator=validators.in_(("A", "M")))

    _components = True

    def __attrs_post_init__(self) -> None:
        """Check the initial trend and level."""
        if (self.initial_level is None) != (self.initial_trend is None):
            raise ValueError("set both initial_level and initial_trend or leave both unset")
        for value in (self.initial_level, self.initial_trend):
            if value is not None and not isfinite(value):
                raise ValueError("initial_level and initial_trend must be finite")
