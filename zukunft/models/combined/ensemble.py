"""Combine named members on their original target scale."""

from __future__ import annotations

import polars as pl
from attrs import field, frozen

from zukunft.evaluation import combine, weights
from zukunft.frames import Names, identity, name_tuple, qcols
from zukunft.metrics import Metric, mae
from zukunft.panel import Panel
from zukunft.splits import Split

from .base import BaseNamedModel


@frozen(init=False)
class Ensemble(BaseNamedModel[pl.DataFrame | None]):
    """Combine named members on their original target scale.

    At each date, the ensemble takes the mean, median or trimmed mean
    of the member forecasts. Alternatively, it uses backtest scores to
    weight members by inverse error or select the best member for each
    group. The same rule applies separately to each requested quantile.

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

    References
    ----------
    [J. M. Bates and C. W. J. Granger (1969). "The Combination of
    Forecasts"](https://doi.org/10.1057/jors.1969.103).
    """

    method: str
    by: tuple[str, ...] = field(converter=name_tuple)
    metric: Metric
    trim: float

    def __init__(
        self,
        *members: str,
        method: str = "mean",
        by: Names = None,
        metric: Metric | None = None,
        cv: int | Split = 3,
        trim: float = 0.1,
    ) -> None:
        if method not in ("mean", "median", "trimmed", "inverse_error", "best"):
            raise ValueError("unknown Ensemble method")
        if not 0 <= trim < 0.5:
            raise ValueError("Ensemble trim must be between zero and one half")
        self.__attrs_init__(
            members=members,
            method=method,
            metric=metric or mae(),
            by=by,
            cv=cv,
            trim=trim,
        )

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
