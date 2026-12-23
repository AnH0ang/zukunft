"""Autoregressive distributed lag models."""

from __future__ import annotations

from types import ModuleType

from attrs import field, frozen, validators

from .base import Window
from .statsmodels import StatsModels, integer


@frozen
class ARDL(StatsModels):
    """Regress the target on its own lags and distributed lags of known inputs.

    Parameters
    ----------
    lags
        Maximum target lag.
    order
        Maximum lag of each selected known regressor.
    trend
        Choose "n", "c", "ct" or "ctt" for no trend, a constant,
        linear or quadratic time trend.
    causal
        Omit the contemporaneous regressor values.
    known
        Numeric regressors available throughout the horizon.
    transforms
        Reversible target transforms.
    fit_kwargs
        Options for statsmodels ARDL.fit.

    Returns
    -------
    ARDL
        An immutable model specification for a Forecaster.
    """

    lags: int = field(default=1, validator=integer(0))
    order: int = field(default=0, validator=integer(0))
    trend: str = field(default="c", validator=validators.in_(("n", "c", "ct", "ctt")))
    causal: bool = False
    _exog_name = "exog_oos"
    _state_space = False

    def __attrs_post_init__(self) -> None:
        """Ensure distributed lag settings have regressors to operate on."""
        if self.causal and not self.order:
            raise ValueError("Causal ARDL requires order >= 1")
        if self.order and not self.known:
            raise ValueError("ARDL with distributed lags requires known regressors")

    def parameters(self, tsa: ModuleType, window: Window) -> dict[str, object]:
        """Resolve target and regressor lags."""
        return dict(
            lags=self.lags, exog=window.x, order=self.order, trend=self.trend, causal=self.causal
        )
