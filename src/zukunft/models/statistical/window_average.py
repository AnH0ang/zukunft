"""Average the last window observations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ...panel import Length, steps
from ._base import Statistical, _positive_integer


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
        else:
            _positive_integer("window", self.window)

    def _durations(self, freq: str) -> dict[str, Any]:
        return {**super()._durations(freq), "window": steps(self.window, freq)}
