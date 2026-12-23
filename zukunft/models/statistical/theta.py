"""Combine the trend and smoothed theta lines."""

from __future__ import annotations

from attrs import field, frozen, validators

from .base import Statistical


@frozen
class Theta(Statistical):
    """Combine the trend and smoothed theta lines.

    The theta coefficient controls how much linear trend the model adds
    to an exponentially smoothed level. The standard method fixes theta at
    two, while the optimized method estimates it from one-step errors.
    Dynamic variants update the trend with each observation. If the model
    detects seasonality, it removes the cycle before fitting and restores
    it in the forecasts.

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

    References
    ----------
    [Vassilios Assimakopoulos and Konstantinos Nikolopoulos (2000). "The theta model:
    a decomposition approach to forecasting"](https://doi.org/10.1016/S0169-2070(00)00066-2).

    [Jose A. Fiorucci et al. (2016). "Models for optimising the theta method and their
    relationship to state space models"](https://doi.org/10.1016/j.ijforecast.2016.02.005).
    """

    method: str = field(
        default="standard",
        validator=validators.in_(("standard", "optimized", "dynamic", "dynamic_optimized")),
    )
