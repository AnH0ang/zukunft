"""Fit a meta-regressor on out-of-fold predictions."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import polars as pl

from ...base.frames import identity, qcols
from ...evaluation import with_actual
from ...panel import Panel
from .base import BaseNamedModel


@dataclass(frozen=True, init=False)
class Stack(BaseNamedModel):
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

    meta: Any
    transforms: tuple = ()

    def __init__(self, *members: str, meta: Any, cv: Any = 5):
        if not members or len(set(members)) != len(members):
            raise ValueError("Stack requires distinct members")
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "meta", meta)
        object.__setattr__(self, "cv", cv)

    def replace(self, **changes: Any) -> Self:
        """Return a variant of the stack."""
        options = {**vars(self), **changes}
        return type(self)(*options.pop("members"), **options)

    def matrix(self, frame: pl.DataFrame, value: str) -> pl.DataFrame:
        """Align member forecasts as columns of the stacking estimator’s input."""
        ids = [k for k in identity(frame) if k != "model"]
        return (
            frame.pivot(on="model", index=ids, values=value)
            .select(*ids, *self.members)
            .drop_nulls(list(self.members))
            .sort(ids)
        )

    def fit_members(self, bt: pl.DataFrame, panel: Panel) -> Any:
        """Train the stacking estimator on held-out predictions."""
        data = with_actual(self.matrix(bt, "pred"), panel).drop_nulls("actual")
        est = copy.deepcopy(self.meta)
        est.fit(data.select(self.members).to_numpy(), data["actual"].to_numpy())
        return est

    def aggregate(self, frame: pl.DataFrame, state: Any, name: str) -> pl.DataFrame:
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
