"""Matrix layout and estimator-specific fit policies for tabular strategies."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from ._base import Tabular


def adapter(estimator: Any) -> str:
    """Identify an adapter by the defining module, including user subclasses."""
    for cls in type(estimator).__mro__:
        package = cls.__module__.partition(".")[0]
        if package in ("lightgbm", "xgboost", "catboost", "sklearn"):
            return package
    return "generic"


def validate(model: Tabular) -> None:
    estimator = model.estimator
    if not callable(getattr(estimator, "fit", None)) or not callable(
        getattr(estimator, "predict", None)
    ):
        raise TypeError("Tabular estimator must have fit and predict methods")
    kind = adapter(estimator)
    if (model.monotone or model.early_stopping is not None) and kind == "generic":
        raise ValueError("monotone and early_stopping require a supported estimator adapter")
    if kind == "sklearn":
        params = estimator.get_params()
        if model.monotone and "monotonic_cst" not in params:
            raise ValueError("monotone requires an estimator with monotonic_cst support")
        if model.early_stopping is not None and not (
            "max_iter" in params and "early_stopping" in params
        ):
            raise ValueError("early_stopping requires an estimator supporting a validation set")


def quantile_params(estimator: Any, q: float) -> dict[str, Any]:
    match adapter(estimator):
        case "lightgbm":
            return {"objective": "quantile", "alpha": q}
        case "xgboost":
            return {"objective": "reg:quantileerror", "quantile_alpha": q}
        case "catboost":
            return {"loss_function": f"Quantile:alpha={q}"}
        case "sklearn":
            parameters = estimator.get_params()
            if "quantile" in parameters:
                return {"quantile": q, **({"loss": "quantile"} if "loss" in parameters else {})}
            if type(estimator).__name__ == "GradientBoostingRegressor":
                return {"loss": "quantile", "alpha": q}
    raise ValueError("quantile_regression requires an estimator with a quantile objective")


@dataclass(frozen=True)
class Encoder:
    """Keep category codes tied to training data across calls and processes."""

    names: tuple[str, ...]
    categories: dict[str, list[Any]]
    native: bool
    dtype: Any
    catboost: bool
    column_major: bool

    @classmethod
    def fit(
        cls, df: pl.DataFrame, names: tuple[str, ...], model: Tabular, *, column_major: bool = False
    ) -> Encoder:
        categories = {
            name: df[name].drop_nulls().unique().sort().to_list()
            for name in names
            if df[name].dtype.base_type() in (pl.Categorical, pl.Enum, pl.Boolean, pl.String)
        }
        backend = adapter(model.estimator)
        native = (
            backend in ("catboost", "lightgbm", "xgboost")
            or "categorical_features" in getattr(model.estimator, "get_params", lambda: {})()
        )
        dtype = {pl.Float32: np.float32, pl.Float64: np.float64}.get(model.dtype, model.dtype)
        return cls(
            names,
            categories,
            native,
            dtype,
            backend == "catboost",
            column_major and backend == "lightgbm",
        )

    @property
    def columns(self) -> list[str]:
        return [
            name
            for name in self.names
            for _ in range(
                1 if self.native or name not in self.categories else len(self.categories[name])
            )
        ]

    def encode(self, df: pl.DataFrame) -> tuple[np.ndarray, pl.Series]:
        columns = []
        unseen = np.zeros(df.height, dtype=np.uint32)
        for name in self.names:
            col = df[name]
            if name in self.categories:
                levels = self.categories[name]
                encoded = col.replace_strict(
                    levels, list(range(len(levels))), default=None, return_dtype=pl.Int32
                )
                unseen += (col.is_not_null() & encoded.is_null()).to_numpy()
                if self.native:
                    if self.catboost:
                        columns.append(encoded.fill_null(-1).to_numpy().astype(object))
                    else:
                        columns.append(encoded.to_numpy())
                else:
                    columns.extend(
                        (encoded == j).cast(pl.Float32).to_numpy() for j in range(len(levels))
                    )
            else:
                columns.append((col if col.dtype.is_float() else col.cast(pl.Float64)).to_numpy())
        if not columns:
            raise ValueError("Estimator has no inputs, add a feature or a known column")
        dtype = object if self.catboost and self.categories else self.dtype
        # Cast while stacking, avoiding a second full-size allocation.
        # LightGBM accepts column-major input directly from Polars columns.
        if self.column_major:
            matrix = np.stack(columns, dtype=dtype, casting="unsafe").T
        else:
            matrix = np.stack(columns, axis=1, dtype=dtype, casting="unsafe")
        return matrix, pl.Series("unseen", unseen)

    def options(self, model: Tabular) -> tuple[dict[str, Any], dict[str, Any]]:
        params: dict[str, Any] = {}
        fit: dict[str, Any] = {}
        kind = adapter(model.estimator)
        if self.native and self.categories:
            indices = [i for i, n in enumerate(self.names) if n in self.categories]
            match kind:
                case "lightgbm":
                    fit["categorical_feature"] = indices
                case "xgboost":
                    params.update(
                        enable_categorical=True,
                        feature_types=[
                            "c" if i in indices else "q" for i in range(len(self.names))
                        ],
                    )
                case "catboost":
                    params["cat_features"] = indices
                case "sklearn":
                    params["categorical_features"] = indices
        if model.monotone:
            constraints = [model.monotone.get(n, 0) for n in self.columns]
            if kind == "sklearn":
                params["monotonic_cst"] = constraints
            elif kind == "xgboost":
                params["monotone_constraints"] = tuple(constraints)
            else:
                params["monotone_constraints"] = constraints
        if kind == "catboost":
            params.update(allow_writing_files=False)
            if not set(model.estimator.get_params()).intersection(
                {"verbose", "logging_level", "silent"}
            ):
                params["verbose"] = False
        return params, fit


def _clone(estimator: Any) -> Any:
    if adapter(estimator) == "generic":
        return copy.deepcopy(estimator)
    try:
        from sklearn.base import clone
    except ImportError:
        return copy.deepcopy(estimator)
    return clone(estimator)


@dataclass(frozen=True)
class _LightGBMPoint:
    """A fitted native booster with the attributes used by a tabular model."""

    booster_: Any
    num_threads: int

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.booster_.feature_importance(importance_type="split")

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.booster_.predict(X, num_threads=self.num_threads)


def _native_lightgbm(model: Tabular, X: np.ndarray, y: np.ndarray) -> _LightGBMPoint | None:
    # sklearn's wrapper serializes and reparses the entire ensemble at the
    # end of each fit. A plain numeric recursive fit can retain the native
    # learner and free its dataset directly. Anything needing sklearn's
    # parameter translation, validation or callbacks stays on its usual path.
    from lightgbm import Dataset, LGBMRegressor, train

    from .recursive import Recursive

    estimator = model.estimator
    if type(estimator) is not LGBMRegressor or type(model) is not Recursive or model.by:
        return None
    opts = estimator.get_params()
    extras = set(opts).difference(LGBMRegressor().get_params())
    threads = opts["n_jobs"]
    if (
        extras - {"verbosity", "verbose", "force_col_wise", "force_row_wise", "deterministic"}
        or opts["class_weight"] is not None
        or opts["objective"] not in (None, "regression")
        or opts["boosting_type"] != "gbdt"
        # Text export rounds split gains, so gain importances need the
        # estimator's normal export and reload to match after persistence.
        or opts["importance_type"] != "split"
        or not isinstance(opts["random_state"], (int, type(None)))
        or not isinstance(threads, int)
        or threads <= 0
        or len(y) < 2
        or X.dtype not in (np.float32, np.float64)
        or y.dtype.kind not in "iuf"
    ):
        return None
    n = opts.pop("n_estimators")
    opts.pop("importance_type")
    opts.pop("class_weight")
    opts["num_threads"] = opts.pop("n_jobs")
    opts["objective"] = "regression"
    opts["metric"] = ["regression"]
    dataset = Dataset(X, label=y, params=opts)
    booster = train(opts, dataset, num_boost_round=n, keep_training_booster=True)
    return _LightGBMPoint(booster.free_dataset(), threads)


def predict_estimator(estimator: Any, X: np.ndarray) -> np.ndarray:
    # Recursive prediction reuses a schema-checked numeric matrix. Calling
    # LightGBM's public Booster avoids repeating sklearn's parameter and
    # matrix validation every step. Subclasses retain their predict method.
    cls = type(estimator)
    if cls.__module__ == "lightgbm.sklearn" and cls.__name__ == "LGBMRegressor":
        booster = estimator.booster_
        options = (
            "num_threads",
            "pred_early_stop",
            "pred_early_stop_freq",
            "pred_early_stop_margin",
        )
        params = {name: booster.params[name] for name in options if name in booster.params}
        return np.asarray(booster.predict(X, **params), dtype=float)
    return np.asarray(estimator.predict(X), dtype=float)


def fit_estimator(
    model: Tabular,
    encoder: Encoder,
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
    validation: tuple[np.ndarray, np.ndarray] | None,
    q: float | None = None,
) -> Any:
    params, fit = encoder.options(model)
    if q is not None:
        params.update(quantile_params(model.estimator, q))
    fit.update(model.fit_kwargs or {})
    kind = adapter(model.estimator)

    def train(
        extra_params: dict[str, Any], extra_fit: dict[str, Any], rows: Any = slice(None)
    ) -> Any:
        estimator = _clone(model.estimator)
        if params or extra_params:
            estimator.set_params(**(params | extra_params))
        options = fit | extra_fit
        if weights is not None:
            options["sample_weight"] = weights[rows]
        estimator.fit(X[rows], y[rows], **options)
        return estimator

    if validation is None:
        if kind == "lightgbm" and not params and not fit and weights is None:
            native = _native_lightgbm(model, X, y)
            if native is not None:
                return native
        return train({}, {})
    train_rows, valid = validation
    if not valid.any() or not train_rows.any():
        raise ValueError(
            "early_stopping requires both train and validation rows, shorten the holdout"
        )
    holdout = {"eval_set": [(X[valid], y[valid])]}
    if kind == "lightgbm":
        from lightgbm import early_stopping

        preliminary = train(
            {},
            {
                **holdout,
                "callbacks": [*fit.get("callbacks", []), early_stopping(10, verbose=False)],
            },
            train_rows,
        )
        best = {"n_estimators": preliminary.best_iteration_}
    elif kind == "xgboost":
        preliminary = train(
            {"early_stopping_rounds": 10}, {**holdout, "verbose": False}, train_rows
        )
        best = {"n_estimators": 1 + preliminary.best_iteration, "early_stopping_rounds": None}
    elif kind == "catboost":
        preliminary = train({}, {**holdout, "early_stopping_rounds": 10}, train_rows)
        param = next(
            (
                k
                for k in ("iterations", "n_estimators", "num_trees", "num_boost_round")
                if k in preliminary.get_params()
            ),
            "iterations",
        )
        best = {param: 1 + preliminary.get_best_iteration()}
    else:
        preliminary = train(
            {"early_stopping": True}, {"X_val": X[valid], "y_val": y[valid]}, train_rows
        )
        best = {"max_iter": preliminary.n_iter_, "early_stopping": False}
    return train(best, {}) if model.refit_full else preliminary
