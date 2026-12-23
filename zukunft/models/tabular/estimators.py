"""Tabular matrix encoding, estimator discovery and holdout training."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
import polars as pl
from attrs import frozen
from numpy.typing import DTypeLike

from .adapter import Adapter, HoldoutAdapter, Predictor
from .catboost import CatBoost
from .lightgbm import LightGBM
from .sklearn import Sklearn
from .xgboost import XGBoost

if TYPE_CHECKING:
    from .base import Tabular

_FLOATS: dict[object, DTypeLike] = {pl.Float32: np.float32, pl.Float64: np.float64}
_ADAPTERS: dict[str, type[Adapter[Predictor]]] = {
    "lightgbm": LightGBM,
    "xgboost": XGBoost,
    "catboost": CatBoost,
    "sklearn": Sklearn,
}


def adapter[E: Predictor](estimator: E) -> Adapter[E]:
    """Find the defining package, including for user subclasses."""
    for cls in type(estimator).__mro__:
        package = cls.__module__.partition(".")[0]
        if package in _ADAPTERS:
            return cast(Adapter[E], _ADAPTERS[package](estimator))
    return Adapter(estimator)


def _one_hot(block: np.ndarray, codes: pl.Series) -> None:
    """Set one indicator per known category and preserve missing rows as NaNs."""
    block.fill(0.0)
    if codes.null_count():
        missing = codes.is_null().to_numpy()
        block[missing] = np.array([np.nan], dtype=np.float32)
        block[~missing, codes.drop_nulls().to_numpy()] = 1.0
    else:
        block[np.arange(len(codes)), codes.to_numpy()] = 1.0


@frozen
class Encoder:
    """Keep category codes tied to training data across calls and processes."""

    names: tuple[str, ...]
    categories: dict[str, list[str | bool]]
    native: bool
    dtype: DTypeLike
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
            or "categorical_features" in getattr(model.estimator, "get_params", dict)()
        )
        dtype = type(model.dtype) if isinstance(model.dtype, pl.DataType) else model.dtype
        return cls(
            names,
            categories,
            native,
            _FLOATS.get(dtype, dtype),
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
        width = len(self.names)
        if not self.native:
            width += sum(len(levels) - 1 for levels in self.categories.values())
        if not width:
            raise ValueError("Estimator has no inputs, add a feature or a known column")
        dtype = object if self.catboost and self.categories else self.dtype
        # Write directly into the estimator's layout. In particular a one-hot
        # column needs no temporary full-length array for each category.
        matrix = np.empty((df.height, width), dtype=dtype, order="F" if self.column_major else "C")
        unseen = np.zeros(df.height, dtype=np.uint32)
        i = 0
        for name in self.names:
            col = df[name]
            if name not in self.categories:
                matrix[:, i] = (col if col.dtype.is_float() else col.cast(pl.Float64)).to_numpy()
                i += 1
                continue
            levels = self.categories[name]
            encoded = col.replace_strict(
                levels, list(range(len(levels))), default=None, return_dtype=pl.Int32
            )
            if encoded.null_count():
                unseen += (col.is_not_null() & encoded.is_null()).to_numpy()
            if self.native:
                matrix[:, i] = (encoded.fill_null(-1) if self.catboost else encoded).to_numpy()
                i += 1
            else:
                _one_hot(matrix[:, i : i + len(levels)], encoded)
                i += len(levels)
        return matrix, pl.Series("unseen", unseen)


def fit_estimator(
    model: Tabular,
    encoder: Encoder,
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray | None,
    validation: tuple[np.ndarray, np.ndarray] | None,
    q: float | None = None,
) -> Predictor:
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
