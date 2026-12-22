"""Smooth nonzero demand sizes and inter-arrival times separately."""

from __future__ import annotations

from attrs import field, frozen, validators

from .base import Statistical
from .parameters import smoothing_weight


@frozen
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

    method: str = field(
        default="classic", validator=validators.in_(("classic", "optimized", "sba"))
    )
    alpha: float = field(default=0.1, validator=smoothing_weight)

    _supports_batch = True

    def can_defer_fitted(self) -> bool:
        """Allow the optimized variant to compute fitted demand on request."""
        return self.method == "optimized"
