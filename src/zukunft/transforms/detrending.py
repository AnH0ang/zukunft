"""Remove and restore a linear trend for each series."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from ..panel import Panel, step_distance
from .base import BasePointTransform


@dataclass(frozen=True)
class Detrend(BasePointTransform):
    """Fit and remove a linear trend from each series."""

    kind = "detrend"
    _per_series = True

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Estimate the slope and intercept relative to each series' cutoff."""
        y = pl.col(panel.target).cast(pl.Float64)
        x = pl.col("__step").cast(pl.Float64).filter(y.is_not_null())
        slope = (pl.cov(x, y.drop_nulls()) / x.var()).fill_nan(0.0).fill_null(0.0)
        aggs = [
            pl.col("cutoff").first().alias("origin"),
            slope.alias("slope"),
            (y.mean() - slope * x.mean()).alias("intercept"),
        ]
        return self.aggregate(panel, aggs)

    def map_value(self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool) -> pl.Expr:
        """Subtract or restore the fitted trend at the row's timestamp."""
        delta = step_distance(pl.col("_zk_origin"), pl.col(p.time), p.freq, p.dtype)
        base = pl.col("_zk_slope") * delta + pl.col("_zk_intercept")
        return x + base if reverse else x - base


def detrend(*, name: str = "detrend") -> Detrend:
    """Remove a least-squares linear trend from each series.

    Parameters
    ----------
    name
        State name.

    Returns
    -------
    Stage
        A stage that restores extrapolated trends on inversion.

    Examples
    --------
    >>> stage = detrend()
    """
    return Detrend(name)
