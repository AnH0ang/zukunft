"""Exponential smoothing with fixed or least-squares estimated alpha."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class SimpleExponentialSmoothing(Statistical):
    """Exponential smoothing with fixed or least-squares estimated alpha.

    Parameters
    ----------
    alpha
        Smoothing weight. None estimates it by minimizing squared error.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SimpleExponentialSmoothing
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.SimpleExponentialSmoothing(alpha=0.25)
    """

    alpha: float | None = None

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the level smoothing weight."""
        super().__post_init__()
        if self.alpha is not None and not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
