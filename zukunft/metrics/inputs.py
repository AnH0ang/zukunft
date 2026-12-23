"""Resolve auxiliary columns on the lazy frame shared by built-in scores."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import polars as pl

from zukunft.frames import Frame, identity, qcols, quantiles

if TYPE_CHECKING:
    from zukunft.panel import Panel


class MetricInputs:
    """Attach the inputs requested by each score to one shared lazy plan."""

    def __init__(self, source: Frame, frame: pl.LazyFrame, panel: Panel | None):
        self.source = source
        self._base = frame
        self.frame = frame
        self.panel = panel
        self._columns: set[str] | None = None

    def fork(self) -> MetricInputs:
        """Start from the same forecast rows without any auxiliary columns."""
        return MetricInputs(self.source, self._base, self.panel)

    def unique_column(self, prefix: str) -> str:
        """Reserve a temporary name distinct from input and previously reserved columns."""
        if self._columns is None:
            self._columns = set(self.frame.collect_schema())
        name = prefix
        while name in self._columns:
            name += "_"
        self._columns.add(name)
        return name

    def scale(
        self,
        name: str,
        season: int | str,
        error: Callable[[pl.Expr], pl.Expr],
        aggregate: Callable[[pl.Expr], pl.Expr] = pl.Expr.mean,
    ) -> pl.Expr:
        """Join the seasonal error scale for each series through each forecast cutoff."""
        from zukunft.panel import steps

        panel = self.panel
        if panel is None:
            raise ValueError(f"{name} requires panel= to compute historical scale")
        column = self.unique_column("_zk_scale")
        keys = list(panel.keys)
        diff = (
            pl.col(panel.target)
            .cast(pl.Float64)
            .diff(steps(season, panel.freq))
            .over(keys, order_by=panel.time)
        )
        history = panel.frame.select(*keys, panel.time, error(diff).alias("_error"))
        on = [*keys, "cutoff"]
        scales = (
            self._base.select(on)
            .unique()
            .join(history, on=keys, nulls_equal=True)
            .filter(pl.col(panel.time) <= pl.col("cutoff"))
            .group_by(on)
            .agg(aggregate(pl.col("_error")).alias(column))
        )
        self.frame = self.frame.join(scales, on=on, how="left", nulls_equal=True)
        return pl.col(column)

    def benchmark(self, vs: str) -> pl.Expr:
        """Align the reference model’s predictions with the other forecast rows."""
        column = self.unique_column("_zk_benchmark")
        on = [k for k in identity(self.source) if k != "model"]
        ref = (
            self.source.lazy()
            .filter(pl.col("model") == vs)
            .select(*on, pl.col("pred").alias(column))
        )
        self.frame = self.frame.join(ref, on=on, how="left", nulls_equal=True)
        return pl.col(column)

    def levels(self, name: str) -> tuple[float, ...]:
        """Read the ordered quantile levels available to the named score."""
        levels = quantiles([float(c[1:]) for c in qcols(self.source)])
        if not levels:
            raise ValueError(f"{name} needs quantile columns")
        return levels
