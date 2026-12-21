"""Multiply the probability of nonzero demand by conditional positive demand."""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
from attrs import define, field, frozen

from ...panel import Panel
from ..tabular import Direct
from .base import BaseNestedModel


@frozen
class Hurdle(BaseNestedModel):
    """Multiply the probability of nonzero demand by conditional positive demand.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> from sklearn.linear_model import LogisticRegression, Ridge
    >>> m = zk.models.Hurdle(LogisticRegression(), Ridge(), features=[zk.lag('y', 1)])
    """

    classifier: Any
    regressor: Any
    features: tuple = field(default=(), converter=tuple)
    transforms: tuple = field(default=(), converter=tuple)

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the shared inputs of the probability and size models."""
        return Direct(self.regressor, features=self.features).inputs(panel)

    def fit_members(self, panel: Panel, h: int, q: tuple) -> tuple:
        """Train separate estimators for occurrence and positive magnitude."""
        from ...forecaster import Forecaster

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

    estimator: Any

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        """Fit the regressor on positive observations and their weights."""
        mask = y > 0
        if "sample_weight" in kwargs:
            kwargs["sample_weight"] = kwargs["sample_weight"][mask]
        if mask.any():
            self.estimator.fit(X[mask], y[mask], **kwargs)
        else:
            self.estimator = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict conditional magnitudes, returning zeros without positive history."""
        return np.zeros(len(X)) if self.estimator is None else self.estimator.predict(X)


@define
class ProbabilityRegressor:
    """Estimate the probability of observing a positive target."""

    estimator: Any
    constant: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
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
