"""CatBoost categorical features and boosting options."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .adapter import HoldoutAdapter, Params

if TYPE_CHECKING:
    from catboost import CatBoostRegressor

    from .base import Tabular
    from .estimators import Encoder


class CatBoost(HoldoutAdapter["CatBoostRegressor"]):
    """Configure CatBoost regressors for tabular forecasts."""

    object_categories = True

    def quantile_params(self, q: float) -> Params:
        """Set the quantile level in CatBoost's loss function."""
        return {"loss_function": f"Quantile:alpha={q}"}

    def options(self, model: Tabular, encoder: Encoder) -> tuple[Params, Params]:
        """Configure categorical columns, constraints and logging without file output."""
        params: Params = {"allow_writing_files": False}
        if not {"verbose", "logging_level", "silent"}.intersection(self.estimator.get_params()):
            params["verbose"] = False
        if encoder.categories:
            params["cat_features"] = encoder.category_indices
        if model.monotone:
            params["monotone_constraints"] = [model.monotone.get(n, 0) for n in encoder.columns]
        return params, {}

    def early_stopping(self, X: np.ndarray, y: np.ndarray, fit: Params) -> tuple[Params, Params]:
        """Use the holdout as the evaluation set with ten rounds of patience."""
        return {}, {"eval_set": [(X, y)], "early_stopping_rounds": 10}

    def refit_params(self, fitted: CatBoostRegressor) -> Params:
        """Set the tree count using the estimator's original iteration parameter."""
        params = fitted.get_params()
        aliases = ("iterations", "n_estimators", "num_trees", "num_boost_round")
        key = next((name for name in aliases if name in params), "iterations")
        return {key: 1 + fitted.get_best_iteration()}
