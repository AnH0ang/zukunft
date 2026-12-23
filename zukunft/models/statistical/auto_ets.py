"""Select an exponential smoothing state-space model by AICc."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class AutoETS(Statistical):
    """Select an exponential smoothing state-space model by AICc.

    Each candidate uses one-step forecast errors to update its level and
    any trend and seasonal components. For each `Z` in the specification,
    the search tries compatible component types. It selects the fit with
    the lowest corrected Akaike information criterion (AICc) and projects
    its final state over the forecast horizon.

    Parameters
    ----------
    model
        ETS error, trend and seasonal specification. ZZZ searches candidates.
    season
        Cycle length in steps or a duration that divides into whole steps.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    AutoETS
        An immutable model specification for a Forecaster.

    References
    ----------
    [Rob J. Hyndman et al. (2002). "A state space framework for automatic forecasting
    using exponential smoothing methods"](https://doi.org/10.1016/S0169-2070(01)00110-8).
    """

    model: str = "ZZZ"

    _components = True
