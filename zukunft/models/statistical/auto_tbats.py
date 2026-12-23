"""Search the Box-Cox, trend and damping options of TBATS."""

from __future__ import annotations

from attrs import frozen

from .tbats import TBATS


@frozen
class AutoTBATS(TBATS):
    """Search the Box-Cox, trend and damping options of TBATS.

    AutoTBATS represents each seasonal pattern with sine and cosine pairs.
    It compares models with no trend, a linear trend or a damped trend,
    allowing a Box-Cox transformation for positive series and ARMA errors
    for serial dependence. It forecasts with the model that has the
    lowest Akaike information criterion (AIC).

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

    References
    ----------
    [Alysha M. De Livera et al. (2011). "Forecasting Time Series With Complex Seasonal
    Patterns Using Exponential Smoothing"](https://doi.org/10.1198/jasa.2011.tm09771).
    """
