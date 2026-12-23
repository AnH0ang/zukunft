"""Select the theta variant with the smallest one-step error."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class AutoTheta(Statistical):
    """Select the theta variant with the smallest one-step error.

    AutoTheta compares four ways to combine a smoothed level with a linear
    trend. Each uses a fixed or updated trend and a theta coefficient fixed at
    two or estimated from the data. The model minimizes the sum of squared
    one-step errors and restores any seasonal pattern removed before fitting.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoTheta
        An immutable model specification for a Forecaster.

    References
    ----------
    [Vassilios Assimakopoulos and Konstantinos Nikolopoulos (2000). "The theta model:
    a decomposition approach to forecasting"](https://doi.org/10.1016/S0169-2070(00)00066-2).

    [Jose A. Fiorucci et al. (2016). "Models for optimising the theta method and their
    relationship to state space models"](https://doi.org/10.1016/j.ijforecast.2016.02.005).
    """
