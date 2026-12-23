"""Structural time series with evolving trends and seasonality."""

from __future__ import annotations

from types import ModuleType

from attrs import field, frozen, validators

from .base import Window
from .statsmodels import StatsModels, integer


@frozen
class UnobservedComponents(StatsModels):
    """Fit a structural time series with statsmodels.

    Parameters
    ----------
    level
        A statsmodels trend specification such as "local level", "local linear
        trend", "random walk" or "smooth trend".
    seasonal
        Optional cycle length in steps.
    stochastic_seasonal
        Allow the seasonal pattern to evolve over time.
    cycle
        Include a cyclical component.
    autoregressive
        Optional autoregressive order for the irregular component.
    known
        Numeric regressors available throughout the horizon.
    transforms
        Reversible target transforms.
    fit_kwargs
        Options for the statsmodels optimizer.

    Returns
    -------
    UnobservedComponents
        An immutable model specification for a Forecaster.
    """

    level: str = field(default="local level", validator=validators.instance_of(str))
    seasonal: int | None = field(default=None, validator=validators.optional(integer(2)))
    stochastic_seasonal: bool = True
    cycle: bool = False
    autoregressive: int | None = field(default=None, validator=validators.optional(integer(1)))

    def parameters(self, tsa: ModuleType, window: Window) -> dict[str, object]:
        """Resolve the state components and training regressors."""
        return dict(
            level=self.level,
            seasonal=self.seasonal,
            cycle=self.cycle,
            stochastic_seasonal=self.stochastic_seasonal,
            autoregressive=self.autoregressive,
            exog=window.x,
        )
