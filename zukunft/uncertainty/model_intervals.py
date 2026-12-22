"""Quantiles produced directly by a fitted model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from attrs import frozen

from .base import Uncertainty

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted
    from zukunft.models.dispatch import Trainable


@frozen
class Native(Uncertainty):
    """Request quantiles directly from each model."""

    kind = "native"
    _native = True
    _model_intervals = True


def native() -> Native:
    """Ask each fitted model for its own quantiles.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> native().kind
    'native'
    """
    return Native()


@frozen
class QuantileRegression(Uncertainty):
    """Fit a direct regressor at each requested probability."""

    kind = "quantile_regression"
    _model_intervals = True

    def check_model(self, name: str, model: Trainable) -> None:
        """Require a direct estimator with a quantile objective."""
        from zukunft.models.tabular import Direct

        if not isinstance(model, Direct):
            raise ValueError(f"{name} quantile_regression requires Direct")
        model.check_quantile(0.5)

    def check_fit(self, q: tuple[float, ...]) -> None:
        """Require explicit training probabilities."""
        if not q:
            raise ValueError("quantile_regression requires quantiles= at fit")

    def check_request(self, fitted: Fitted, h: int, q: tuple[float, ...]) -> None:
        """Only allow quantiles that were fitted."""
        if not set(q) <= set(fitted.quantiles):
            raise ValueError("fit the requested quantiles first")


def quantile_regression() -> QuantileRegression:
    """Train a separate direct estimator for each quantile.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> quantile_regression().kind
    'quantile_regression'
    """
    return QuantileRegression()
