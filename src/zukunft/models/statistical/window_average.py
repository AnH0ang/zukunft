"""Average the last window observations."""

from __future__ import annotations

from typing import Any

from attrs import Attribute, field, frozen

from ...panel import Length, steps
from .base import Statistical, positive_integer


@frozen
class WindowAverage(Statistical):
    """Average the last window observations.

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

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.WindowAverage(window=5)
    """

    window: Length = field(default=1)

    _supports_batch = True

    @window.validator
    def _validate_window(self, attribute: Attribute, window: Length) -> None:
        if isinstance(window, str):
            steps(window, window)
        else:
            positive_integer(self, attribute, window)

    def durations(self, freq: str) -> dict[str, Any]:
        """Resolve the averaging window and season to panel steps."""
        return {**super().durations(freq), "window": steps(self.window, freq)}
