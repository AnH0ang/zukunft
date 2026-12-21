"""Fitted estimator groups, diagnostics and prediction assembly."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from ...panel import Panel
from ._estimators import Encoder, predict_estimator
from ._frames import _clean, _groups

if TYPE_CHECKING:
    from ._base import Tabular


@dataclass
class _EstimatorSet:
    encoder: Encoder
    point: Any
    quantiles: dict[float, Any]

    def predict(self, frame: pl.DataFrame, qs: Sequence[float], index: int = 0) -> pl.DataFrame:
        X, unseen = self.encoder.encode(frame)

        def values(model: Any) -> np.ndarray:
            result = predict_estimator(model, X)
            return result if result.ndim == 1 else result[:, index]

        result = pl.DataFrame({"pred": values(self.point), "unseen": unseen})
        for q in qs:
            if q not in self.quantiles:
                raise ValueError(f"Quantile {q} was not fitted, include it during fit")
            result = result.with_columns(pl.Series(f"q{round(q, 4)}", values(self.quantiles[q])))
        return result


@dataclass
class _Fitted:
    spec: Tabular
    h: int
    names: tuple[str, ...]
    plan: dict[int, list[int]]
    merged: set[tuple[Any, ...]]
    training: Panel = field(repr=False)
    models: dict[tuple[int, tuple[Any, ...]], _EstimatorSet] = field(default_factory=dict)
    history: pl.DataFrame | None = field(default=None, repr=False)
    tail: pl.DataFrame | None = field(default=None, repr=False)
    future_rows: dict[int, pl.DataFrame] = field(default_factory=dict, repr=False)
    unseen: pl.DataFrame | None = None

    def insample(self) -> pl.DataFrame:
        # Forecasts do not need a second inference pass over the entire
        # training matrix. Rebuild that matrix once, only for diagnostics,
        # residual-based methods or transforms that request fitted values.
        if self.history is None:
            clamp = min(self.plan)
            rows = self.spec._frame(self.training, self.names, clamp, self.h).collect()
            self.history = self._run(
                rows, [*self.training.keys, self.training.time], clamp, ()
            ).drop("unseen")
        return self.history.clone()

    def importance(self) -> pl.DataFrame:
        rows = []
        for (clamp, _), m in self.models.items():
            value = getattr(m.point, "feature_importances_", getattr(m.point, "coef_", None))
            if value is None:
                continue
            coeff = np.abs(np.atleast_2d(value))
            for i, step in enumerate(self.spec._importance_steps(self, clamp)):
                for name, score in zip(
                    m.encoder.columns, coeff[min(i, len(coeff) - 1)], strict=True
                ):
                    rows.append((step, name, float(score)))
        raw = pl.DataFrame(
            rows,
            schema={"step": pl.UInt32, "feature": pl.String, "importance": pl.Float64},
            orient="row",
        )
        return (
            raw.group_by("step", "feature").agg(pl.col("importance").sum()).sort("step", "feature")
        )

    def _run(
        self, frame: pl.DataFrame, ids: list[str], clamp: int, qs: Sequence[float], index: int = 0
    ) -> pl.DataFrame:
        _clean(frame, self.names)
        rows = []
        for group, df in _groups(frame, self.spec.by or (), self.merged).items():
            if (clamp, group) not in self.models:
                raise ValueError(f"No fitted estimator for group {group}, refit the model")
            model = self.models[clamp, group]
            rows.append(df[ids].hstack(model.predict(df, qs, index)))
        return rows[0] if len(rows) == 1 else pl.concat(rows)

    def _columns(self, panel: Panel) -> list[str]:
        return list(dict.fromkeys([*panel.keys, panel.time, *self.names, *(self.spec.by or ())]))

    def _finish(self, panel: Panel, parts: list[pl.DataFrame]) -> pl.DataFrame:
        result = pl.concat(parts)
        self.unseen = result.group_by(panel.keys).agg(pl.col("unseen").sum())
        return result.drop("unseen").sort([*panel.keys, panel.time])

    def predict(
        self,
        panel: Panel,
        h: int,
        quantiles: Sequence[float] | None = None,
        *,
        errors: pl.DataFrame | None = None,
    ) -> pl.DataFrame:
        if self.spec.capabilities.requires_h and h > self.h:
            raise ValueError("Requested horizon exceeds fitted horizon, increase h during fit")
        return self.spec._predict(self, panel, h, quantiles or (), errors)
