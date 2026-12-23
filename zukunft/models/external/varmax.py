"""Joint autoregression with moving-average errors and shared regressors."""

from __future__ import annotations

from types import ModuleType

from attrs import field, frozen

from .base import Window
from .statsmodels import StatsModels, orders


@frozen
class VARMAX(StatsModels):
    """Fit statsmodels VARMAX to aligned series in key order.

    Parameters
    ----------
    order
        Vector autoregressive and moving-average orders. With both positive,
        identification may require additional restrictions.
    trend
        Deterministic terms such as "c" for an intercept.
    error_cov_type
        Use "unstructured" or "diagonal" innovation covariance.
    measurement_error
        Include observation noise.
    known
        Numeric regressors with the same values across series at each time.
    transforms
        Reversible target transforms.
    fit_kwargs
        Options for the statsmodels optimizer.

    Returns
    -------
    VARMAX
        An immutable model specification for a Forecaster.
    """

    order: tuple[int, int] = field(default=(1, 0), converter=tuple, validator=orders(2))
    trend: str = "c"
    error_cov_type: str = "unstructured"
    measurement_error: bool = False
    multivariate: bool = field(default=True, init=False)

    def __attrs_post_init__(self) -> None:
        """Check that the model has dynamics."""
        if not any(self.order):
            raise ValueError("VARMAX needs at least one positive order")

    def parameters(self, tsa: ModuleType, window: Window) -> dict[str, object]:
        """Resolve the lag and error structure."""
        return dict(
            order=self.order,
            trend=self.trend,
            error_cov_type=self.error_cov_type,
            measurement_error=self.measurement_error,
            exog=window.x,
        )
