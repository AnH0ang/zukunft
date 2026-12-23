"""Average the last window complete seasons by seasonal position."""

from __future__ import annotations

from attrs import frozen

from .window_average import WindowAverage


@frozen
class SeasonalWindowAverage(WindowAverage):
    """Forecast each seasonal position from its most recent observations.

    For each position, the model averages the last `window` values spaced
    one season apart. It repeats these means in order, starting with the
    next position after the training cutoff.

    Parameters
    ----------
    window
        Number of recent cycles contributing to each seasonal average.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SeasonalWindowAverage
        An immutable model specification for a Forecaster.

    References
    ----------
    [Nixtla. "SeasonalWindowAverage" in the StatsForecast
    API](https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#seasonalwindowaverage).
    """

    _supports_batch = True
    _components = True
