"""Fit a piecewise polynomial trend with evenly spaced knots."""

from __future__ import annotations

from attrs import Attribute, field, frozen, validators

from .base import BaseTrend
from .parameters import positive_integer


@frozen
class SplineTrend(BaseTrend):
    """Extrapolate a least-squares B-spline trend with uniform knots.

    The model fits a weighted sum of overlapping piecewise polynomials
    along with any known regressors. Beyond the last knot, it can hold
    the trend fixed, extend its tangent or continue the final polynomial.
    Native Gaussian prediction intervals account for estimation of the
    regression coefficients.

    Parameters
    ----------
    n_knots
        Number of knots including the first and last training observations.
    degree
        Polynomial degree of each segment. Use 1 for a piecewise linear
        trend or 3 for a cubic spline.
    extrapolation
        Use ``"constant"`` to hold the fitted endpoint, ``"linear"`` to
        extend its tangent, or ``"continue"`` to extend the last polynomial.
    known
        Additional numeric regressors available throughout the horizon.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SplineTrend
        An immutable model specification for a Forecaster.

    References
    ----------
    [Carl de Boor (1972). "On calculating with
    B-splines"](https://doi.org/10.1016/0021-9045(72)90080-9).
    """

    n_knots: int = field(default=5)
    degree: int = field(default=1, validator=positive_integer)
    extrapolation: str = field(
        default="constant", validator=validators.in_(("constant", "linear", "continue"))
    )

    @n_knots.validator
    def _validate_knots(self, _: Attribute[int], n_knots: int) -> None:
        if type(n_knots) is not int or n_knots < 2:
            raise ValueError("n_knots requires an integer of at least two")
