"""Common training contract for scikit-learn compatible estimators."""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Final, Protocol, cast, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .base import Tabular
    from .estimators import Encoder

type Params = dict[str, object]


class Predictor(Protocol):
    """Fitted model that accepts an encoded feature matrix."""

    def predict(self, X: np.ndarray, /) -> ArrayLike:
        """Return one or more predictions per row."""
        ...


class Estimator(Predictor, Protocol):
    """Minimum interface for a user-supplied regressor."""

    def fit(self, X: np.ndarray, y: np.ndarray, /) -> object:
        """Train on a feature matrix and its corresponding targets."""
        ...


@runtime_checkable
class Configurable(Estimator, Protocol):
    """Estimator with scikit-learn's parameter management interface."""

    def get_params(self) -> Params:
        """Read the current parameters."""
        ...

    def set_params(self, **params: object) -> object:
        """Update the requested parameters."""
        ...


class Adapter[E: Predictor]:
    """Support any object with fit and predict, without importing scikit-learn."""

    native_categories = False
    column_major = False
    object_categories = False

    def __init__(self, estimator: E) -> None:
        self.estimator: Final = estimator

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

    def clone(self) -> E:
        """Copy the estimator before fitting it to a new group or horizon."""
        return copy.deepcopy(self.estimator)

    def fit(
        self: Adapter[Estimator],
        model: Tabular,
        X: np.ndarray,
        y: np.ndarray,
        params: Params,
        fit: Params,
    ) -> Predictor:
        """Fit a fresh clone, leaving the model's original estimator untouched."""
        estimator = self.clone()
        if params:
            cast(Configurable, estimator).set_params(**params)
        estimator.fit(X, y, **fit)
        return estimator

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return the estimator's predictions as a floating-point array."""
        return np.asarray(self.estimator.predict(X), dtype=float)


class HoldoutAdapter[Fitted: Predictor](Adapter[Configurable], ABC):
    """Translate holdout and refit options for scikit-learn compatible regressors."""

    native_categories = True

    def validate(self, model: Tabular) -> None:
        """Check optional capabilities that vary within the backend."""

    def clone(self) -> Configurable:
        """Use scikit-learn's clone when available and a deep copy otherwise."""
        try:
            from sklearn.base import BaseEstimator, clone
        except ImportError:
            return super().clone()
        return clone(cast(BaseEstimator, self.estimator))

    @abstractmethod
    def early_stopping(self, X: np.ndarray, y: np.ndarray, fit: Params) -> tuple[Params, Params]:
        """Add the holdout and early stopping settings to the preliminary fit."""

    @abstractmethod
    def refit_params(self, fitted: Fitted) -> Params:
        """Reuse the selected number of boosting rounds on the full history."""
