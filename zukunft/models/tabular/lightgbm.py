"""LightGBM training, including native boosters for numeric recursive models."""

from __future__ import annotations

from collections.abc import Iterable
from inspect import signature
from typing import TYPE_CHECKING, cast

import numpy as np
from attrs import frozen

from .adapter import HoldoutAdapter, Params, Predictor

if TYPE_CHECKING:
    from lightgbm import Booster, LGBMRegressor

    from .base import Tabular
    from .estimators import Encoder


@frozen
class LightGBMPoint:
    """A fitted native booster with the attributes used by a tabular model."""

    booster_: Booster
    num_threads: int

    @property
    def feature_importances_(self) -> np.ndarray:
        """Return the number of splits that use each feature."""
        return self.booster_.feature_importance(importance_type="split")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict with the native booster using the training thread count."""
        return np.asarray(self.booster_.predict(X, num_threads=self.num_threads))


class LightGBM(HoldoutAdapter["LGBMRegressor"]):
    """Configure LightGBM and retain native boosters for numeric recursive fits."""

    column_major = True

    def quantile_params(self, q: float) -> Params:
        """Configure LightGBM's quantile loss and target probability."""
        return {"objective": "quantile", "alpha": q}

    def options(self, model: Tabular, encoder: Encoder) -> tuple[Params, Params]:
        """Map categorical columns and monotonic constraints to LightGBM arguments."""
        params: Params = {}
        fit: Params = {}
        if encoder.categories:
            fit["categorical_feature"] = encoder.category_indices
        if model.monotone:
            params["monotone_constraints"] = [model.monotone.get(n, 0) for n in encoder.columns]
        return params, fit

    def early_stopping(self, X: np.ndarray, y: np.ndarray, fit: Params) -> tuple[Params, Params]:
        """Append the stopping callback while retaining user callbacks."""
        from lightgbm import early_stopping

        existing = cast(Iterable[object], fit.get("callbacks", ()))
        callbacks = [*existing, early_stopping(10, verbose=False)]
        if "eval_X" in signature(self.estimator.fit).parameters:
            return {}, {"eval_X": X, "eval_y": y, "callbacks": callbacks}
        # LightGBM before 4.7 accepts only the paired validation set.
        return {}, {"eval_set": [(X, y)], "callbacks": callbacks}

    def refit_params(self, fitted: LGBMRegressor) -> Params:
        """Reuse the best iteration count selected on the holdout."""
        return {"n_estimators": fitted.best_iteration_}

    def fit(
        self, model: Tabular, X: np.ndarray, y: np.ndarray, params: Params, fit: Params
    ) -> Predictor:
        """Train eligible recursive models directly and use the wrapper otherwise."""
        # A plain numeric recursive fit can skip the sklearn wrapper's
        # serialization and reparse of the entire ensemble at each cutoff.
        from lightgbm import Dataset, LGBMRegressor, train

        from .recursive import Recursive

        if (
            params
            or fit
            or type(self.estimator) is not LGBMRegressor
            or type(model) is not Recursive
            or model.by
        ):
            return super().fit(model, X, y, params, fit)

        opts = self.estimator.get_params()
        extras = set(opts).difference(LGBMRegressor().get_params())
        threads = opts["n_jobs"]
        if (
            extras - {"verbosity", "verbose", "force_col_wise", "force_row_wise", "deterministic"}
            or opts["class_weight"] is not None
            or opts["objective"] not in (None, "regression")
            or opts["boosting_type"] != "gbdt"
            # Text export rounds split gains. Use the wrapper's own reload
            # to keep gain importances identical after persistence.
            or opts["importance_type"] != "split"
            or not isinstance(opts["random_state"], (int, type(None)))
            or not isinstance(threads, int)
            or threads <= 0
            or len(y) < 2
            or X.dtype not in (np.float32, np.float64)
            or y.dtype.kind not in "iuf"
        ):
            return super().fit(model, X, y, params, fit)

        n = opts.pop("n_estimators")
        opts.pop("importance_type")
        opts.pop("class_weight")
        opts["num_threads"] = opts.pop("n_jobs")
        opts["objective"] = "regression"
        opts["metric"] = ["regression"]
        dataset = Dataset(X, label=y, params=opts)
        booster = train(opts, dataset, num_boost_round=n, keep_training_booster=True)
        return LightGBMPoint(booster.free_dataset(), threads)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Use the native booster for standard regressors and honor custom overrides."""
        # Reuse the validated matrix without skipping subclass overrides.
        from lightgbm import LGBMRegressor

        if type(self.estimator) is not LGBMRegressor:
            return super().predict(X)
        booster = self.estimator.booster_
        options = (
            "num_threads",
            "pred_early_stop",
            "pred_early_stop_freq",
            "pred_early_stop_margin",
        )
        params = {name: booster.params[name] for name in options if name in booster.params}
        return np.asarray(booster.predict(X, **params), dtype=float)
