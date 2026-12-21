"""Average the last window observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...panel import Length, steps
from .base import Statistical


@dataclass(frozen=True)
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

    window: Length = 1

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the window length."""
        super().__post_init__()
        if isinstance(self.window, str):
            steps(self.window, self.window)
        elif type(self.window) is not int or self.window < 1:
            raise ValueError("window requires a positive integer")

    def durations(self, freq: str) -> dict[str, Any]:
        """Resolve the averaging window and season to panel steps."""
        return {**super().durations(freq), "window": steps(self.window, freq)}
