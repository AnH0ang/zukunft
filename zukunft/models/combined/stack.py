"""Fit a meta-regressor on out-of-fold predictions."""

from __future__ import annotations

import copy

import numpy as np
import polars as pl
from attrs import frozen

from zukunft.evaluation import with_actual
from zukunft.frames import identity, qcols
from zukunft.models.tabular.adapter import Estimator, Predictor
from zukunft.panel import Panel
from zukunft.splits import Split

from .base import BaseNamedModel


@frozen(init=False)
class Stack(BaseNamedModel[Predictor]):
    """Fit a meta-regressor on out-of-fold predictions.

    Parameters
    ----------
    members
        Names of input models.
    meta
        Estimator fitted on out-of-fold predictions.
    cv
        Inner evaluation schedule.

    Returns
    -------
    Stack
        A learned combination of named forecasts.

    Examples
    --------
    >>> import zukunft as zk
    >>> from sklearn.linear_model import Ridge
    >>> zk.models.Stack('a', 'b', meta=Ridge()).cv
    5
    """

    meta: Estimator

    def __init__(self, *members: str, meta: Estimator, cv: int | Split = 5) -> None:
        self.__attrs_init__(members=members, meta=meta, cv=cv)

    def matrix(self, frame: pl.DataFrame, value: str) -> pl.DataFrame:
        """Align member forecasts as columns of the stacking estimator’s input."""
        ids = [k for k in identity(frame) if k != "model"]
        return (
            frame.pivot(on="model", index=ids, values=value)
            .select(*ids, *self.members)
            .drop_nulls(list(self.members))
            .sort(ids)
        )

    def fit_members(self, bt: pl.DataFrame, panel: Panel) -> Predictor:
        """Train the stacking estimator on held-out predictions."""
        data = with_actual(self.matrix(bt, "pred"), panel).drop_nulls("actual")
        est = copy.deepcopy(self.meta)
        est.fit(data.select(self.members).to_numpy(), data["actual"].to_numpy())
        return est

    def aggregate(self, frame: pl.DataFrame, state: Predictor, name: str) -> pl.DataFrame:
        """Apply the fitted estimator to each forecast column."""
        ids = [k for k in identity(frame) if k != "model"]
        out = None
        for c in ["pred", *qcols(frame)]:
            wide = self.matrix(frame, c)
            series = pl.Series(
                c,
                np.asarray(state.predict(wide.select(self.members).to_numpy())).reshape(-1),
                dtype=pl.Float64,
            )
            if out is None:
                out = wide.select(ids)
            out = out.with_columns(series)
        assert out is not None
        return out.with_columns(model=pl.lit(name, dtype=pl.Categorical))
