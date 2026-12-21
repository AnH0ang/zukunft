"""Multiply the probability of nonzero demand by conditional positive demand."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from ...panel import Panel
from ..tabular import Direct
from ._base import _Nested


@dataclass(frozen=True)
class Hurdle(_Nested):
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
    features: tuple = ()
    transforms: tuple = ()

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the shared inputs of the probability and size models."""
        return Direct(self.regressor, features=self.features).inputs(panel)

    def _fit(self, panel: Panel, h: int, q: tuple) -> tuple:
        from ...forecaster import Forecaster

        features = self.features or [pl.col(panel.time).cast(pl.Float64).alias("_time")]
        probability = Direct(_Probability(self.classifier), features=features)
        size = Direct(_Positive(self.regressor), features=features)
        return (
            Forecaster({"inner": probability}).fit(panel, h, q),
            Forecaster({"inner": size}).fit(panel, h, q),
        )

    def _reduce(self, values: pl.Expr) -> pl.Expr:
        return values.product()


@dataclass
class _Positive:
    estimator: Any

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        mask = y > 0
        if "sample_weight" in kwargs:
            kwargs["sample_weight"] = kwargs["sample_weight"][mask]
        if mask.any():
            self.estimator.fit(X[mask], y[mask], **kwargs)
        else:
            self.estimator = None

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X)) if self.estimator is None else self.estimator.predict(X)


@dataclass
class _Probability:
    estimator: Any
    constant: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        labels = y > 0
        if labels.all() or not labels.any():
            self.constant = float(labels[0])
        else:
            self.estimator.fit(X, labels, **kwargs)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (
            np.full(len(X), self.constant)
            if self.constant is not None
            else self.estimator.predict_proba(X)[:, 1]
        )
