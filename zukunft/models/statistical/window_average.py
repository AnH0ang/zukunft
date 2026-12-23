"""Average the last window observations."""

from __future__ import annotations

from attrs import Attribute, field, frozen

from zukunft.panel import Length, steps

from .base import Statistical
from .parameters import Durations, period_size, positive_integer


@frozen
class WindowAverage(Statistical):
    """Forecast the mean of the most recent observations.

    The model gives equal weight to the last `window` observations and
    discards older values. It computes the mean once at the forecast
    cutoff and uses it for every future step.

    Parameters
    ----------
    window
        Number of recent observations to average.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    WindowAverage
        An immutable model specification for a Forecaster.

    References
    ----------
    [Nixtla. "WindowAverage" in the StatsForecast
    API](https://nixtlaverse.nixtla.io/statsforecast/src/core/models.html#windowaverage).
    """

    window: Length = field(default=1)

    _supports_batch = True

    @window.validator
    def _validate_window(self, attribute: Attribute[Length], window: Length) -> None:
        if isinstance(window, str):
            period_size(window)
        else:
            positive_integer(self, attribute, window)

    def durations(self, freq: str) -> Durations:
        """Resolve the averaging window and season to panel steps."""
        return {**super().durations(freq), "window": steps(self.window, freq)}
