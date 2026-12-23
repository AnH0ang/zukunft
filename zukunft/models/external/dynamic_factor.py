"""Shared latent dynamics across multiple time series."""

from __future__ import annotations

from types import ModuleType

from attrs import field, frozen

from .base import Window
from .statsmodels import StatsModels, integer


@frozen
class DynamicFactor(StatsModels):
    """Estimate latent factors driving aligned targets with statsmodels.

    Parameters
    ----------
    k_factors
        Number of shared factors. Use fewer factors than series.
    factor_order
        Autoregressive order of the factors.
    error_order
        Autoregressive order of the observation errors.
    error_cov_type
        Choose "scalar", "diagonal" or "unstructured" covariance.
    known
        Numeric regressors with the same values across series at each time.
    transforms
        Reversible target transforms.
    fit_kwargs
        Options for the statsmodels optimizer.

    Returns
    -------
    DynamicFactor
        An immutable model specification for a Forecaster.
    """

    k_factors: int = field(default=1, validator=integer(1))
    factor_order: int = field(default=1, validator=integer(0))
    error_order: int = field(default=0, validator=integer(0))
    error_cov_type: str = "diagonal"
    multivariate: bool = field(default=True, init=False)

    def parameters(self, tsa: ModuleType, window: Window) -> dict[str, object]:
        """Resolve latent factor and observation error dynamics."""
        return dict(
            k_factors=self.k_factors,
            factor_order=self.factor_order,
            error_order=self.error_order,
            error_cov_type=self.error_cov_type,
            exog=window.x,
        )
