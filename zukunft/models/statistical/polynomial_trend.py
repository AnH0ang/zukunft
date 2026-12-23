"""Fit a polynomial trend and optional known regressors by least squares."""

from __future__ import annotations

from attrs import Attribute, field, frozen, validators

from .base import BaseTrend


@frozen
class PolynomialTrend(BaseTrend):
    """Extrapolate a polynomial fitted to equally spaced observations.

    The first observation has index zero. Native Gaussian prediction
    intervals account for estimation of the regression coefficients.

    Parameters
    ----------
    degree
        Highest power of the time index. Use 1 for a linear trend or 0
        for regression on the intercept and known columns alone.
    with_intercept
        Include a constant term. Without one the trend starts at zero.
    known
        Additional numeric regressors available throughout the horizon.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    PolynomialTrend
        An immutable model specification for a Forecaster.
    """

    degree: int = field(default=1)
    with_intercept: bool = field(default=True, validator=validators.instance_of(bool))

    @degree.validator
    def _validate_degree(self, _: Attribute[int], degree: int) -> None:
        if type(degree) is not int or degree < 0:
            raise ValueError("degree requires a non-negative integer")

    def __attrs_post_init__(self) -> None:
        """Require at least one regression term."""
        if not (self.degree or self.with_intercept or self.known):
            raise ValueError("degree=0 requires an intercept or known regressors")
