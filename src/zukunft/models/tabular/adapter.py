"""Common training contract for scikit-learn compatible estimators."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .base import Tabular
    from .estimators import Encoder

Params = dict[str, Any]


class Adapter:
    """Support any object with fit and predict, without importing scikit-learn."""

    native_categories = False
    column_major = False
    object_categories = False

    def __init__(self, estimator: Any) -> None:
        self.estimator = estimator

    def validate(self, model: Tabular) -> None:
        """Reject constraints and holdouts that need a backend-specific adapter."""
        if model.monotone or model.early_stopping is not None:
            raise ValueError("monotone and early_stopping require a supported estimator adapter")

    def quantile_params(self, q: float) -> Params:
        """Reject quantile regression unless a backend defines a quantile loss."""
        raise ValueError("quantile_regression requires an estimator with a quantile objective")

    def options(self, model: Tabular, encoder: Encoder) -> tuple[Params, Params]:
        """Return estimator parameters and fit arguments in encoded column order."""
        return {}, {}

    def clone(self) -> Any:
        """Copy the estimator before fitting it to a new group or horizon."""
        return copy.deepcopy(self.estimator)

    def fit(self, model: Tabular, X: np.ndarray, y: np.ndarray, params: Params, fit: Params) -> Any:
        """Fit a fresh clone, leaving the model's original estimator untouched."""
        estimator = self.clone()
        if params:
            estimator.set_params(**params)
        estimator.fit(X, y, **fit)
        return estimator

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the estimator's predictions as a floating-point array."""
        return np.asarray(self.estimator.predict(X), dtype=float)


class HoldoutAdapter(Adapter, ABC):
    """Translate holdout and refit options for scikit-learn compatible regressors."""

    native_categories = True

    def validate(self, model: Tabular) -> None:
        """Check optional capabilities that vary within the backend."""

    def clone(self) -> Any:
        """Use scikit-learn's clone when available and a deep copy otherwise."""
        try:
            from sklearn.base import clone
        except ImportError:
            return super().clone()
        return clone(self.estimator)

    @abstractmethod
    def early_stopping(self, X: np.ndarray, y: np.ndarray, fit: Params) -> tuple[Params, Params]:
        """Add the holdout and early stopping settings to the preliminary fit."""

    @abstractmethod
    def refit_params(self, fitted: Any) -> Params:
        """Reuse the selected number of boosting rounds on the full history."""
