"""Repeat the most recent season."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class SeasonalNaive(Statistical):
    """Repeat the most recent season.

    Each step takes the last observed value at the same position in the
    seasonal cycle. With a period of seven days, for example, every future
    Monday takes the value from the last observed Monday.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalNaive
        An immutable model specification for a Forecaster.

    References
    ----------
    [Rob J. Hyndman and George Athanasopoulos (2021). "Forecasting: Principles
    and Practice", §5.2, Seasonal naïve method](https://otexts.com/fpp3/toolbox.html).
    """

    _supports_batch = True
    _components = True
