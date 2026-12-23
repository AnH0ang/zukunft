"""Use all observations from the same seasonal position."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class SeasonalAverage(Statistical):
    """Forecast each seasonal position with its historical mean.

    The model groups observations by their position in the cycle, including
    any partial cycle, and repeats the sequence of means. For monthly data
    with a yearly cycle, every January forecast is the mean of all past Januaries.
    Native intervals pool the residual variance across seasonal positions
    and account for the number of observations in each mean.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalAverage
        An immutable model specification for a Forecaster.

    References
    ----------
    [sktime developers. "NaiveForecaster", seasonal mean
    strategy](https://www.sktime.net/docs/api-reference/sktimeforecastingnaivenaiveforecaster/).
    """

    _supports_batch = True
    _components = True
