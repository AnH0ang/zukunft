"""Fit a meta-regressor on out-of-fold predictions."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import polars as pl

from ..._utils import identity, qcols
from ...evaluation import with_actual
from ...panel import Panel
from ._base import _Named


@dataclass(frozen=True, init=False)
class Stack(_Named):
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

    def _matrix(self, frame: pl.DataFrame, value: str) -> pl.DataFrame:
        ids = [k for k in identity(frame) if k != "model"]
        return (
            frame.pivot(on="model", index=ids, values=value)
            .select(*ids, *self.members)
            .drop_nulls(list(self.members))
            .sort(ids)
        )

    def _fit(self, bt: pl.DataFrame, panel: Panel) -> Any:
        data = with_actual(self._matrix(bt, "pred"), panel).drop_nulls("actual")
        est = copy.deepcopy(self.meta)
        est.fit(data.select(self.members).to_numpy(), data["actual"].to_numpy())
        return est

    def _aggregate(self, frame: pl.DataFrame, state: Any, name: str) -> pl.DataFrame:
        ids = [k for k in identity(frame) if k != "model"]
        out = None
        for c in ["pred", *qcols(frame)]:
            wide = self._matrix(frame, c)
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
