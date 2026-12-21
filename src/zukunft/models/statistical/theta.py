"""Combine the trend and smoothed theta lines."""

from __future__ import annotations

from attrs import field, frozen, validators

from .base import Statistical


@frozen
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

    method: str = field(
        default="standard",
        validator=validators.in_(("standard", "optimized", "dynamic", "dynamic_optimized")),
    )
