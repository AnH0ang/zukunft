"""Smooth nonzero demand sizes and inter-arrival times separately."""

from __future__ import annotations

from dataclasses import dataclass

from .base import Statistical


@dataclass(frozen=True)
class Croston(Statistical):
    """Smooth nonzero demand sizes and inter-arrival times separately.

    Parameters
    ----------
    method
        Choose classic, optimized or sba for bias correction.
    alpha
        Size and interval smoothing weight for classic and SBA estimates.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Croston
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Croston(method="sba")
    """

    method: str = "classic"
    alpha: float = 0.1

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the smoothing weight and method."""
        super().__post_init__()
        if self.alpha is not None and not 0 <= self.alpha <= 1:
            raise ValueError("alpha must be between 0 and 1")
        if self.method not in ("classic", "optimized", "sba"):
            raise ValueError("Croston method must be classic, optimized or sba")

    def can_defer_fitted(self) -> bool:
        """Allow the optimized variant to compute fitted demand on request."""
        return self.method == "optimized"
