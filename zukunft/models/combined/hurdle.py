"""Multiply the probability of nonzero demand by conditional positive demand."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np
import polars as pl
from attrs import define, field, frozen

from zukunft.models.tabular import Direct
from zukunft.panel import Panel

from .base import BaseNestedModel

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from zukunft.features import Feature
    from zukunft.forecaster import Fitted
    from zukunft.models.tabular.adapter import Estimator
    from zukunft.transforms import TransformStage


class Classifier(Protocol):
    """Binary classifier used to estimate nonzero demand."""

    def fit(self, X: np.ndarray, y: np.ndarray, /) -> object:
        """Fit binary labels from the feature matrix."""
        ...

    def predict_proba(self, X: np.ndarray, /) -> np.ndarray:
        """Return probabilities of zero and positive demand for each row."""
        ...


@frozen
class Hurdle(BaseNestedModel):
    """Forecast demand by modeling its occurrence and size separately.

    For each forecast step, a classifier learns whether demand is positive
    from all training examples. A separate regressor learns demand size
    from positive examples alone. Multiplying the probability of positive
    demand by its predicted size gives the expected demand.

    Parameters
    ----------
    classifier
        Classifier estimating the probability of positive demand.
    regressor
        Regressor estimating demand size when positive.
    features
        Derived inputs evaluated in order on the available history.
    transforms
        Ordered transformations applied before fitting and reversed after
        prediction.

    Returns
    -------
    Hurdle
        Conditional mean weighted by positive demand probability.

    References
    ----------
    [John G. Cragg (1971). "Some Statistical Models for Limited Dependent
    Variables with Application to the Demand for Durable Goods"](https://doi.org/10.2307/1909582).
    """

    classifier: Classifier
    regressor: Estimator
    features: tuple[Feature, ...] = field(default=(), converter=tuple)
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the shared inputs of the probability and size models."""
        return Direct(self.regressor, features=self.features).inputs(panel)

    def fit_members(self, panel: Panel, h: int, q: tuple[float, ...]) -> tuple[Fitted, ...]:
        """Train separate estimators for occurrence and positive magnitude."""
        from zukunft.forecaster import Forecaster

        features = self.features or [pl.col(panel.time).cast(pl.Float64).alias("_time")]
        probability = Direct(ProbabilityRegressor(self.classifier), features=features)
        size = Direct(PositiveRegressor(self.regressor), features=features)
        return (
            Forecaster({"inner": probability}).fit(panel, h, q),
            Forecaster({"inner": size}).fit(panel, h, q),
        )

    def reduce_values(self, values: pl.Expr) -> pl.Expr:
        """Multiply the occurrence probability by the conditional magnitude."""
        return values.product()


@define
class PositiveRegressor:
    """Estimate the target conditional on a positive observation."""

    estimator: Estimator | None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: np.ndarray) -> None:
        """Fit the regressor on positive observations and their weights."""
        mask = y > 0
        if "sample_weight" in kwargs:
            kwargs["sample_weight"] = kwargs["sample_weight"][mask]
        if mask.any() and self.estimator is not None:
            self.estimator.fit(X[mask], y[mask], **kwargs)
        else:
            self.estimator = None

    def predict(self, X: np.ndarray) -> ArrayLike:
        """Predict conditional magnitudes, returning zeros without positive history."""
        return np.zeros(len(X)) if self.estimator is None else self.estimator.predict(X)


@define
class ProbabilityRegressor:
    """Estimate the probability of observing a positive target."""

    estimator: Classifier
    constant: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: np.ndarray) -> None:
        """Train a classifier or record the sole observed class."""
        labels = y > 0
        if labels.all() or not labels.any():
            self.constant = float(labels[0])
        else:
            self.estimator.fit(X, labels, **kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the probability of a positive target."""
        return (
            np.full(len(X), self.constant)
            if self.constant is not None
            else self.estimator.predict_proba(X)[:, 1]
        )
