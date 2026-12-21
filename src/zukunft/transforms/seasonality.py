"""Remove and restore a periodic profile for each series."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from ..panel import Length, Panel, step_distance, steps
from .base import BasePointTransform, training_history


@dataclass(frozen=True)
class Deseasonalize(BasePointTransform):
    """Remove a recurring additive or multiplicative effect from each series."""

    kind = "deseasonalize"
    _per_series = True
    season: Length
    method: str

    def __post_init__(self) -> None:
        """Check the seasonal period and adjustment method."""
        if self.method not in ("additive", "multiplicative"):
            raise ValueError("deseasonalize method must be additive or multiplicative.")
        if isinstance(self.season, int) and self.season < 1:
            raise ValueError("deseasonalize needs a positive seasonal period.")

    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Estimate the mean seasonal effect at each phase of the cycle."""
        by = panel.keys
        hist = training_history(panel)
        y = pl.col(panel.target).cast(pl.Float64)
        season = steps(self.season, panel.freq)
        hist = hist.with_columns((pl.col("__step") % season).alias("_phase"))
        avg = y.mean().over(by)
        effects = y / avg if self.method == "multiplicative" else y - avg
        hist = hist.with_columns(effects.alias("_effect"))
        phases = hist.group_by(*by, "_phase").agg(
            pl.col("_effect").mean().alias("_effect"), pl.col("cutoff").first().alias("origin")
        )
        return (
            phases.group_by(by)
            .agg(pl.col("origin").first(), pl.col("_effect").sort_by("_phase").alias("seasonal"))
            .sort(by)
        )

    def map_value(self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool) -> pl.Expr:
        """Remove or restore the seasonal effect for a timestamp."""
        delta = step_distance(pl.col("_zk_origin"), pl.col(p.time), p.freq, p.dtype)
        phase = delta % steps(self.season, p.freq)
        base = pl.col("_zk_seasonal").list.get(phase, null_on_oob=True)
        if self.method == "multiplicative":
            return x * base if reverse else x / base
        return x + base if reverse else x - base


def deseasonalize(
    season: Length, *, method: str = "additive", name: str = "deseasonalize"
) -> Deseasonalize:
    """Remove and restore a seasonal profile per series.

    Parameters
    ----------
    season
        Length of one seasonal cycle.
    method
        Use 'additive' to subtract the seasonal effect or 'multiplicative' to divide
        by it.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A seasonal transformation.

    Examples
    --------
    >>> stage = deseasonalize(7)
    """
    return Deseasonalize(name, season, method)
