"""Validate the forecast origin and construct its future grid."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from ..panel import Length, Panel, steps
from ..preprocessing import Stage, preprocess


def horizon(h: Length, p: Panel) -> int:
    """Resolve a positive forecast length in panel steps."""
    n = steps(h, p.freq)
    if n < 1:
        raise ValueError("h must span at least one step")
    return n


def prepare(panel: Panel, stages: Sequence[Stage]) -> tuple[Panel, pl.DataFrame]:
    """Resolve the cutoff and return preprocessed history with its validation report."""
    cutoff = panel.cutoff
    if cutoff is None:
        cut = panel.cutoffs().collect()["cutoff"]
        if cut.n_unique() != 1 or cut.null_count():
            raise ValueError(
                "Series end apart or have no target. Specify cutoff='latest', 'series', or a timestamp"
            )
        cutoff = cut[0]
    p = preprocess(stages, panel.as_of(cutoff))
    report = p.validate()
    bad = report.filter(
        (pl.col("duplicates") + pl.col("off_grid") + pl.col("gaps") > 0)
        | pl.col("varying_static")
        | pl.col("null_time")
    )
    if len(bad):
        raise ValueError(
            f"fit requires a regular grid and constant static columns. Inspect validate() and use preprocessing.fill_gaps() for gaps.\n{bad}"
        )
    return p, report.select(*p.keys, "length")


def missing(panel: Panel, h: int, grid: pl.DataFrame | None = None) -> pl.DataFrame:
    """Find missing future values within each known column’s declared lead."""
    idx = [*panel.keys, panel.time]
    if not panel.known:
        return (
            panel.frame.select(*idx, pl.lit(None, dtype=pl.String).alias("column"))
            .limit(0)
            .collect()
        )
    # Restrict the lookup to the actual forecast grid. A timestamp between
    # grid points can have the same integer step as a requested timestamp.
    source = panel._masked if panel._masked is not None else panel.frame
    if panel.cutoff not in (None, "series", "latest"):
        source = source.filter(pl.col(panel.time) > pl.lit(panel.cutoff).cast(panel.dtype))
    expected = panel.future(h) if grid is None else grid.lazy()
    future = expected.select(*idx, pl.col("step").alias("__step")).join(
        source.select(*idx, *panel.known), on=idx, how="left", nulls_equal=True
    )
    return (
        pl.concat(
            [
                future.filter(
                    pl.col(c).is_null()
                    & (pl.col("__step") <= panel.lead.get(c, h))
                    & (
                        (pl.col("level") == "/".join(panel._hierarchy.levels[-1]))
                        if c in panel._omitted and panel._hierarchy is not None
                        else pl.lit(True)
                    )
                ).select(*idx, pl.lit(c).alias("column"))
                for c in panel.known
            ]
        )
        .sort(*idx, "column")
        .collect()
    )


def future_grid(panel: Panel, h: int, reports: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Reuse fitted keys for a common integer cutoff, otherwise build the panel's grid."""
    if not reports or not isinstance(panel.cutoff, int):
        return panel.future(h).collect()
    keys = panel.keys
    series = (
        pl.concat([report.select(keys) for report in reports]).unique().sort(keys)
        if len(reports) > 1
        else reports[0].select(keys)
    )
    step = pl.Series("step", range(1, h + 1), dtype=pl.UInt32)
    grid = pl.DataFrame([step]).with_columns(
        pl.lit(panel.cutoff, dtype=panel.dtype).alias("cutoff"),
        (pl.col("step").cast(pl.Int64) * int(panel.freq[:-1]) + panel.cutoff)
        .cast(panel.dtype)
        .alias(panel.time),
    )
    return series.join(grid, how="cross")
