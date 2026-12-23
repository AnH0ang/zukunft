"""Fitted estimator groups, diagnostics and prediction assembly."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from attrs import define, field

from zukunft.frames import qname
from zukunft.panel import Panel

from .estimators import Encoder, adapter
from .frames import GroupKey, partition_groups, validate_finite

if TYPE_CHECKING:
    from .adapter import Predictor
    from .base import Tabular


@define
class EstimatorSet:
    """Store the encoder and estimators trained on one group's features."""

    encoder: Encoder
    point: Predictor
    quantiles: dict[float, Predictor]

    def predict(self, frame: pl.DataFrame, qs: Sequence[float], index: int = 0) -> pl.DataFrame:
        """Encode a frame once for the point forecast and requested quantiles."""
        X, unseen = self.encoder.encode(frame)

        def values(model: Predictor) -> np.ndarray:
            result = adapter(model).predict(X)
            return result if result.ndim == 1 else result[:, index]

        columns = {"pred": values(self.point), "unseen": unseen}
        for q in qs:
            if q not in self.quantiles:
                raise ValueError(f"Quantile {q} was not fitted, include it during fit")
            columns[qname(q)] = values(self.quantiles[q])
        return pl.DataFrame(columns)


@define(eq=False)
class FittedTabular:
    """Store fitted regressors by training step and group."""

    spec: Tabular
    h: int
    names: tuple[str, ...]
    plan: dict[int, list[int]]
    merged: set[GroupKey]
    training: Panel = field(repr=False)
    models: dict[tuple[int, GroupKey], EstimatorSet] = field(factory=dict)
    history: pl.DataFrame | None = field(default=None, repr=False)
    tail: pl.DataFrame | None = field(default=None, repr=False)
    future_rows: dict[int, pl.DataFrame] = field(factory=dict, repr=False)
    unseen: pl.DataFrame | None = None

    def covers_future(self, panel: Panel, h: int, future: pl.DataFrame) -> bool:
        """Check that the cached feature rows cover the exact forecast grid."""
        if panel is not self.training or h != self.h or not self.future_rows:
            return False
        rows = self.future_rows.values()
        if sum(map(len, rows)) != len(future):
            return False
        # A step number alone cannot distinguish an off-grid timestamp.
        ids = [*panel.keys, panel.time]
        cached = pl.concat([frame.select(ids) for frame in rows]).sort(ids)
        return cached.equals(future.select(ids))

    def insample(self) -> pl.DataFrame:
        """Compute and cache fitted predictions for the earliest training step."""
        # Forecasts do not need a second inference pass over the entire
        # training matrix. Rebuild that matrix once, only for diagnostics,
        # residual-based methods or transforms that request fitted values.
        if self.history is None:
            clamp = min(self.plan)
            rows = self.spec.training_rows(self.training, self.names, clamp, self.h).collect()
            self.history = self.predict_groups(
                rows, [*self.training.keys, self.training.time], clamp, ()
            ).drop("unseen")
        return self.history.clone()

    def importance(self) -> pl.DataFrame:
        """Sum absolute importances by forecast step and source feature."""
        rows = []
        for (clamp, _), model in self.models.items():
            value = getattr(
                model.point, "feature_importances_", getattr(model.point, "coef_", None)
            )
            if value is None:
                continue
            coeff = np.abs(np.atleast_2d(value))
            for i, step in enumerate(self.spec.importance_steps(self, clamp)):
                scores = coeff[min(i, len(coeff) - 1)]
                for name, score in zip(model.encoder.columns, scores, strict=True):
                    rows.append((step, name, float(score)))
        raw = pl.DataFrame(
            rows,
            schema={"step": pl.UInt32, "feature": pl.String, "importance": pl.Float64},
            orient="row",
        )
        return (
            raw.group_by("step", "feature").agg(pl.col("importance").sum()).sort("step", "feature")
        )

    def predict_groups(
        self, frame: pl.DataFrame, ids: list[str], clamp: int, qs: Sequence[float], index: int = 0
    ) -> pl.DataFrame:
        """Predict each group with its fitted estimator for the given step."""
        validate_finite(frame, self.names)
        rows = []
        for group, df in partition_groups(frame, self.spec.by, self.merged).items():
            if (clamp, group) not in self.models:
                raise ValueError(f"No fitted estimator for group {group}, refit the model")
            model = self.models[clamp, group]
            rows.append(df[ids].hstack(model.predict(df, qs, index)))
        return rows[0] if len(rows) == 1 else pl.concat(rows)

    def prediction_columns(self, panel: Panel) -> list[str]:
        """List the identifiers, features and group labels needed for prediction."""
        return list(dict.fromkeys([*panel.keys, panel.time, *self.names, *self.spec.by]))

    def combine_predictions(self, panel: Panel, parts: list[pl.DataFrame]) -> pl.DataFrame:
        """Record unseen categories per series and sort predictions by key and time."""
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
        """Check the fitted horizon and forecast with the original strategy."""
        if self.spec.capabilities.requires_h and h > self.h:
            raise ValueError("Requested horizon exceeds fitted horizon, increase h during fit")
        return self.spec.predict_steps(self, panel, h, quantiles or (), errors)
