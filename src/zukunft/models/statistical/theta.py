"""Combine the trend and smoothed theta lines."""

from __future__ import annotations

from dataclasses import dataclass

from ._base import Statistical


@dataclass(frozen=True)
class Theta(Statistical):
    """Combine the trend and smoothed theta lines.

    Parameters
    ----------
    method
        Choose standard, optimized, dynamic or dynamic_optimized.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Theta
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Theta(method="dynamic")
    """

    method: str = "standard"

    def __post_init__(self) -> None:
        """Check the theta method."""
        super().__post_init__()
        if self.method not in ("standard", "optimized", "dynamic", "dynamic_optimized"):
            raise ValueError(
                "Theta method must be standard, optimized, dynamic or dynamic_optimized"
            )
