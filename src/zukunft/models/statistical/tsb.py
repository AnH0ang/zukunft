"""Smooth demand size and the probability of occurrence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import Statistical


@dataclass(frozen=True)
class TSB(Statistical):
    """Smooth demand size and the probability of occurrence.

    Parameters
    ----------
    alpha_d
        Weight for the latest nonzero demand size.
    alpha_p
        Weight for the latest indicator of positive demand.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    TSB
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.TSB(alpha_d=0.2, alpha_p=0.1)
    """

    alpha_d: float = 0.1
    alpha_p: float = 0.1

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check demand and probability smoothing weights."""
        super().__post_init__()
        if self.alpha_d is not None and not 0 <= self.alpha_d <= 1:
            raise ValueError("alpha_d must be between 0 and 1")
        if self.alpha_p is not None and not 0 <= self.alpha_p <= 1:
            raise ValueError("alpha_p must be between 0 and 1")

    def settings(self) -> dict[str, Any]:
        """Map the demand and occurrence smoothing parameters to the kernel inputs."""
        args = super().settings()
        args["alpha"] = args.pop("alpha_d")
        args["beta"] = args.pop("alpha_p")
        return args
