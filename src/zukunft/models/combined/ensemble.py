"""Combine named members on their original target scale."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Self

import polars as pl

from ...base.frames import Names, identity, names, qcols
from ...evaluation import combine, weights
from ...metrics import Metric, mae
from ...panel import Panel
from .base import BaseNamedModel


@dataclass(frozen=True, init=False)
class Ensemble(BaseNamedModel):
    """Combine named members on their original target scale.

    Parameters
    ----------
    members
        Names of models in the same forecaster.
    method
        Aggregation rule. Choose mean, median, trimmed, inverse_error or best.
    trim
        Fraction removed from each tail for the trimmed mean.
    metric
        Score used to learn weights or choose a member.
    by
        Grouping columns for separate weights.
    cv
        Inner validation schedule or number of expanding folds.

    Returns
    -------
    Ensemble
        A combination on the original scale.

    Examples
    --------
    >>> import zukunft as zk
    >>> zk.models.Ensemble('a', 'b').members
    ('a', 'b')
    """

    method: str
    by: tuple[str, ...]
    metric: Metric
    trim: float
    transforms: tuple = ()

    def __init__(
        self,
        *members: str,
        method: str = "mean",
        by: Names = None,
        metric: Metric | None = None,
        cv: Any = 3,
        trim: float = 0.1,
    ):
        if not members or len(set(members)) != len(members):
            raise ValueError("Ensemble requires distinct members")
        if method not in ("mean", "median", "trimmed", "inverse_error", "best"):
            raise ValueError("unknown Ensemble method")
        if not 0 <= trim < 0.5:
            raise ValueError("Ensemble trim must be between zero and one half")
        for key, value in dict(
            members=members,
            method=method,
            metric=metric or mae(),
            by=tuple(names(by)),
            cv=cv,
            trim=trim,
        ).items():
            object.__setattr__(self, key, value)

    def replace(self, **changes: Any) -> Self:
        """Return a variant of the combination."""
        options = {**vars(self), **changes}
        return type(self)(*options.pop("members"), **options)

    @property
    def learned(self) -> bool:
        """Whether this aggregation rule requires validation scores."""
        return self.method in ("inverse_error", "best")

    def fit_members(self, bt: pl.DataFrame, panel: Panel) -> pl.DataFrame:
        """Estimate the member weights from backtest scores."""
        return weights(bt, self.metric, self.by, panel, self.method)

    def aggregate(self, frame: pl.DataFrame, state: pl.DataFrame | None, name: str) -> pl.DataFrame:
        """Combine member forecasts using the selected rule or learned weights."""
        if state is not None:
            return combine(frame, state, name)
        ids = [k for k in identity(frame) if k != "model"]
        cols = pl.col("pred", *qcols(frame))
        if self.method == "median":
            expr = cols.median()
        elif self.method == "trimmed":
            k = int(self.trim * len(self.members))
            expr = cols.sort().slice(k, len(self.members) - 2 * k).mean()
        else:
            expr = cols.mean()
        return frame.group_by(ids).agg(expr).with_columns(model=pl.lit(name, dtype=pl.Categorical))
