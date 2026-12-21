"""Training options for supported scikit-learn regressors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .adapter import HoldoutAdapter, Params

if TYPE_CHECKING:
    from sklearn.ensemble import HistGradientBoostingRegressor

    from .base import Tabular
    from .estimators import Encoder


class Sklearn(HoldoutAdapter["HistGradientBoostingRegressor"]):
    """Adapt scikit-learn regressors according to their supported parameters."""

    native_categories = False

    def validate(self, model: Tabular) -> None:
        """Check support for monotonic constraints and explicit validation data."""
        params = self.estimator.get_params()
        if model.monotone and "monotonic_cst" not in params:
            raise ValueError("monotone requires an estimator with monotonic_cst support")
        if model.early_stopping is not None and not (
            "max_iter" in params and "early_stopping" in params
        ):
            raise ValueError("early_stopping requires an estimator supporting a validation set")

    def quantile_params(self, q: float) -> Params:
        """Select the quantile objective and level for the regressor."""
        params = self.estimator.get_params()
        if "quantile" in params:
            return {"quantile": q, **({"loss": "quantile"} if "loss" in params else {})}
        if type(self.estimator).__name__ == "GradientBoostingRegressor":
            return {"loss": "quantile", "alpha": q}
        return super().quantile_params(q)

    def options(self, model: Tabular, encoder: Encoder) -> tuple[Params, Params]:
        """Configure categorical inputs and constraints in feature order."""
        params: Params = {}
        if encoder.native and encoder.categories:
            params["categorical_features"] = encoder.category_indices
        if model.monotone:
            params["monotonic_cst"] = [model.monotone.get(n, 0) for n in encoder.columns]
        return params, {}

    def early_stopping(self, X: np.ndarray, y: np.ndarray, fit: Params) -> tuple[Params, Params]:
        """Supply validation arrays and enable early stopping."""
        return {"early_stopping": True}, {"X_val": X, "y_val": y}

    def refit_params(self, fitted: HistGradientBoostingRegressor) -> Params:
        """Refit for the selected iteration count with early stopping disabled."""
        return {"max_iter": fitted.n_iter_, "early_stopping": False}
