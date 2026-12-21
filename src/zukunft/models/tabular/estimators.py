"""Tabular matrix encoding, estimator discovery and holdout training."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from .adapter import Adapter, HoldoutAdapter
from .catboost import CatBoost
from .lightgbm import LightGBM
from .sklearn import Sklearn
from .xgboost import XGBoost

if TYPE_CHECKING:
    from .base import Tabular

_ADAPTERS: dict[str, type[Adapter]] = {
    "lightgbm": LightGBM,
    "xgboost": XGBoost,
    "catboost": CatBoost,
    "sklearn": Sklearn,
}


def adapter(estimator: Any) -> Adapter:
    """Find the defining package, including for user subclasses."""
    for cls in type(estimator).__mro__:
        package = cls.__module__.partition(".")[0]
        if package in _ADAPTERS:
            return _ADAPTERS[package](estimator)
    return Adapter(estimator)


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
        """Learn category codes and select the estimator's matrix layout."""
        categories = {
            name: df[name].drop_nulls().unique().sort().to_list()
            for name in names
            if df[name].dtype.base_type() in (pl.Categorical, pl.Enum, pl.Boolean, pl.String)
        }
        backend = adapter(model.estimator)
        native = (
            backend.native_categories
            or "categorical_features" in getattr(model.estimator, "get_params", lambda: {})()
        )
        dtype = {pl.Float32: np.float32, pl.Float64: np.float64}.get(model.dtype, model.dtype)
        return cls(
            names,
            categories,
            native,
            dtype,
            backend.object_categories,
            column_major and backend.column_major,
        )

    @property
    def columns(self) -> list[str]:
        """Return source names in matrix order, repeating them for one-hot columns."""
        if self.native:
            return list(self.names)
        columns = []
        for name in self.names:
            count = len(self.categories[name]) if name in self.categories else 1
            columns.extend([name] * count)
        return columns

    @property
    def category_indices(self) -> list[int]:
        """Return the positions of native categorical inputs."""
        return [i for i, name in enumerate(self.names) if name in self.categories]

    def encode(self, df: pl.DataFrame) -> tuple[np.ndarray, pl.Series]:
        """Build the estimator matrix and count unseen categories in each row."""
        columns = []
        unseen = np.zeros(df.height, dtype=np.uint32)
        for name in self.names:
            col = df[name]
            if name not in self.categories:
                columns.append((col if col.dtype.is_float() else col.cast(pl.Float64)).to_numpy())
                continue
            levels = self.categories[name]
            encoded = col.replace_strict(
                levels, list(range(len(levels))), default=None, return_dtype=pl.Int32
            )
            unseen += (col.is_not_null() & encoded.is_null()).to_numpy()
            if self.catboost:
                columns.append(encoded.fill_null(-1).to_numpy().astype(object))
            elif self.native:
                columns.append(encoded.to_numpy())
            else:
                columns.extend(
                    (encoded == j).cast(pl.Float32).to_numpy() for j in range(len(levels))
                )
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


def fit_estimator(
    model: Tabular,
    encoder: Encoder,
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
    validation: tuple[np.ndarray, np.ndarray] | None,
    q: float | None = None,
) -> Any:
    """Fit one point or quantile estimator with optional holdout selection."""
    backend = adapter(model.estimator)
    params, fit = backend.options(model, encoder)
    if q is not None:
        params.update(backend.quantile_params(q))
    fit.update(model.fit_kwargs or {})
    if weights is not None:
        fit["sample_weight"] = weights
    if validation is None or not isinstance(backend, HoldoutAdapter):
        return backend.fit(model, X, y, params, fit)

    train, valid = validation
    if not valid.any() or not train.any():
        raise ValueError(
            "early_stopping requires both train and validation rows, shorten the holdout"
        )
    stop_params, stop_fit = backend.early_stopping(X[valid], y[valid], fit)
    if weights is not None:
        stop_fit["sample_weight"] = weights[train]
    preliminary = backend.fit(model, X[train], y[train], params | stop_params, fit | stop_fit)
    if not model.refit_full:
        return preliminary
    return backend.fit(model, X, y, params | backend.refit_params(preliminary), fit)
