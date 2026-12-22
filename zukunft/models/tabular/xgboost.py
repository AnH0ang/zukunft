"""XGBoost feature types and boosting options."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .adapter import HoldoutAdapter, Params

if TYPE_CHECKING:
    from xgboost.sklearn import XGBRegressor

    from .base import Tabular
    from .estimators import Encoder


class XGBoost(HoldoutAdapter["XGBRegressor"]):
    """Configure XGBoost regressors for tabular forecasts."""

    def quantile_params(self, q: float) -> Params:
        """Set the quantile loss and target probability for XGBoost."""
        return {"objective": "reg:quantileerror", "quantile_alpha": q}

    def options(self, model: Tabular, encoder: Encoder) -> tuple[Params, Params]:
        """Map categorical columns to feature types and order the constraints."""
        params: Params = {}
        if encoder.categories:
            params["enable_categorical"] = True
            params["feature_types"] = [
                "c" if n in encoder.categories else "q" for n in encoder.names
            ]
        if model.monotone:
            params["monotone_constraints"] = tuple(
                model.monotone.get(n, 0) for n in encoder.columns
            )
        return params, {}

    def early_stopping(self, X: np.ndarray, y: np.ndarray, fit: Params) -> tuple[Params, Params]:
        """Use a quiet validation run with ten rounds of patience."""
        return {"early_stopping_rounds": 10}, {"eval_set": [(X, y)], "verbose": False}

    def refit_params(self, fitted: XGBRegressor) -> Params:
        """Convert the best zero-based iteration to a tree count for refitting."""
        return {"n_estimators": 1 + fitted.best_iteration, "early_stopping_rounds": None}
