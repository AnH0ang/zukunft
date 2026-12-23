"""Fit trigonometric seasonality with an exponential smoothing state space."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class TBATS(Statistical):
    """Fit trigonometric seasonality with an exponential smoothing state space.

    TBATS estimates how many sine and cosine pairs to use for each cycle
    and updates them with each forecast error. This specification uses an
    undamped trend, applies a Box-Cox transformation to positive series and
    assumes uncorrelated errors. Forecasts extend the trend and cycles and
    reverse any transformation.

    Parameters
    ----------
    season
        One period or a list of distinct periods, in steps or durations.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    TBATS
        An immutable model specification for a Forecaster.

    References
    ----------
    [Alysha M. De Livera et al. (2011). "Forecasting Time Series With Complex Seasonal
    Patterns Using Exponential Smoothing"](https://doi.org/10.1198/jasa.2011.tm09771).
    """

    _components = True
    _multiple_seasons = True
