"""Smooth nonzero demand sizes and inter-arrival times separately."""

from __future__ import annotations

from attrs import field, frozen, validators

from .base import Statistical
from .parameters import smoothing_weight


@frozen
class Croston(Statistical):
    """Smooth nonzero demand sizes and inter-arrival times separately.

    Each positive demand updates two exponential smoothers. The forecast
    for every future step is the smoothed size divided by the smoothed
    interval. The optimized variant fits the two smoothing weights separately.
    The Syntetos–Boylan approximation (SBA) multiplies the ratio by
    `1 - alpha / 2` to reduce bias.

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

    References
    ----------
    [J. D. Croston (1972). "Forecasting and Stock Control for Intermittent
    Demands"](https://doi.org/10.1057/jors.1972.50).

    [Aris A. Syntetos and John E. Boylan (2005). "The accuracy of intermittent
    demand estimates"](https://doi.org/10.1016/j.ijforecast.2004.10.001).

    [Nikolaos Kourentzes (2014). "On intermittent demand model optimisation and
    selection"](https://doi.org/10.1016/j.ijpe.2014.06.007).
    """

    method: str = field(
        default="classic", validator=validators.in_(("classic", "optimized", "sba"))
    )
    alpha: float = field(default=0.1, validator=smoothing_weight)

    _supports_batch = True

    def can_defer_fitted(self) -> bool:
        """Allow the optimized variant to compute fitted demand on request."""
        return self.method == "optimized"
