"""Exponential smoothing with multiple seasonal cycles and ARMA errors."""

from __future__ import annotations

from math import isfinite

from attrs import field, frozen

from .base import Statistical


@frozen(kw_only=True)
class BATS(Statistical):
    """Fit exponential smoothing with a separate effect for each seasonal phase.

    BATS stores a full cycle of effects for each period. Each observation
    updates the level, any trend and the current phase of each cycle.
    Forecasts combine these components with any predictable ARMA error
    and reverse the optional Box-Cox transformation. AIC selects the
    optional components whose settings are left at ``None``.

    Parameters
    ----------
    season
        One period or distinct periods in steps or durations. The default
        of one fits a nonseasonal model.
    use_box_cox
        Transform positive targets before fitting. Automatic selection skips
        the transform for histories containing zeros or negative values.
    box_cox_bounds
        Lower and upper bounds for the power. Use (0, 0) for a fixed log
        transform with ``use_box_cox=True``. A power of one preserves additive
        forecasts. Other positive powers map values below the inverse's
        domain to zero. A negative power raises an error if a prediction
        reaches the upper limit of the inverse transform.
    use_trend
        Include an additive slope on the fitted scale.
    use_damped_trend
        Dampen the slope geometrically when a trend is present.
    use_arma_errors
        Compare a stationary ARMA model for the errors with white noise.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    BATS
        An immutable model specification for a Forecaster.

    References
    ----------
    [Alysha M. De Livera et al. (2011). "Forecasting Time Series With Complex Seasonal
    Patterns Using Exponential Smoothing"](https://doi.org/10.1198/jasa.2011.tm09771).
    """

    use_box_cox: bool | None = None
    box_cox_bounds: tuple[float, float] = field(default=(0.0, 1.0), converter=tuple)
    use_trend: bool | None = None
    use_damped_trend: bool | None = None
    use_arma_errors: bool = True

    _components = True
    _multiple_seasons = True

    def __attrs_post_init__(self) -> None:
        """Validate component switches and Box-Cox limits."""
        for name in ("use_box_cox", "use_trend", "use_damped_trend", "use_arma_errors"):
            value = getattr(self, name)
            if value is None and name != "use_arma_errors":
                continue
            if type(value) is not bool:
                raise ValueError(f"{name} requires a boolean")
        if self.use_trend is False and self.use_damped_trend:
            raise ValueError("use_damped_trend=True requires a trend")
        if (
            len(self.box_cox_bounds) != 2
            or not all(isfinite(x) for x in self.box_cox_bounds)
            or self.box_cox_bounds[0] > self.box_cox_bounds[1]
        ):
            raise ValueError("box_cox_bounds requires two finite ordered limits")
