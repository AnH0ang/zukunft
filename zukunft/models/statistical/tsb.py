"""Smooth demand size and the probability of occurrence."""

from __future__ import annotations

from attrs import field, frozen

from .base import Statistical
from .kernels import Settings
from .parameters import smoothing_weight


@frozen
class TSB(Statistical):
    """Smooth demand size and the probability of occurrence.

    TSB updates the probability of demand at every step and the mean
    demand size only when demand is positive. Multiplying the two
    smoothed estimates gives the forecast per step. A run of zeros
    gradually lowers the forecast as the estimated probability falls.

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

    References
    ----------
    [Ruud H. Teunter et al. (2011). "Intermittent demand: Linking forecasting to inventory
    obsolescence"](https://doi.org/10.1016/j.ejor.2011.05.018).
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
