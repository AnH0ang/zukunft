"""Estimate a local level, linear trend and seasonal component."""

from __future__ import annotations

from attrs import field, frozen

from .holt import Holt
from .parameters import smoothing_weight


@frozen
class HoltWinters(Holt):
    """Estimate a local level, linear trend and seasonal component.

    Each observation updates the level, slope and seasonal effect for its
    position in the cycle. Forecasts extend the trend, with optional damping,
    and reuse the latest seasonal effects. Additive seasonality shifts the
    forecast by a fixed amount, while multiplicative seasonality scales it.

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
    error_type
        Use ``"A"`` for additive errors and seasonality or ``"M"`` for
        multiplicative errors and seasonality on a strictly positive series.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    HoltWinters
        An immutable model specification for a Forecaster.

    References
    ----------
    [Charles C. Holt (1957, reprinted 2004). "Forecasting seasonals and trends by
    exponentially weighted moving averages"](https://doi.org/10.1016/j.ijforecast.2003.09.015).

    [Peter R. Winters (1960). "Forecasting Sales by Exponentially Weighted Moving
    Averages"](https://doi.org/10.1287/mnsc.6.3.324).
    """

    gamma: float | None = field(default=None, validator=smoothing_weight)
