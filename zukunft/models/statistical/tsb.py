"""Smooth demand size and the probability of occurrence."""

from __future__ import annotations

from attrs import field, frozen

from .base import Statistical
from .kernels import Settings
from .parameters import smoothing_weight


@frozen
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

    alpha_d: float = field(default=0.1, validator=smoothing_weight)
    alpha_p: float = field(default=0.1, validator=smoothing_weight)

    _supports_batch = True

    def settings(self) -> Settings:
        """Map the demand and occurrence smoothing parameters to the kernel inputs."""
        args = super().settings()
        args["alpha"] = args.pop("alpha_d")
        args["beta"] = args.pop("alpha_p")
        return args
