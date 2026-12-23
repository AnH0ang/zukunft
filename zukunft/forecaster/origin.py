"""Validate the forecast origin and construct its future grid."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl

from zukunft.panel import Length, Panel, steps
from zukunft.panel.grid import future_rows
from zukunft.preprocessing import Stage, preprocess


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
                "Series end apart or have no target. "
                "Specify cutoff='latest', 'series', or a timestamp"
            )
        # A Python datetime loses fractional microseconds. Keep a nanosecond
        # origin as its physical integer until the panel casts it back.
        if isinstance(cut.dtype, pl.Datetime) and cut.dtype.time_unit == "ns":
            cutoff = cut.to_physical()[0]
        else:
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
            "fit requires a regular grid and constant static columns. "
            f"Inspect validate() and use preprocessing.fill_gaps() for gaps.\n{bad}"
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
    source = future_rows(panel)
    expected = panel.future(h) if grid is None else grid.lazy()
    future = expected.select(*idx, pl.col("step").alias("__step")).join(
        source.select(*idx, *panel.known), on=idx, how="left", nulls_equal=True
    )
    missing_values = []
    for column in panel.known:
        required = pl.col("__step") <= panel.lead.get(column, h)
        if column in panel._omitted and panel._hierarchy is not None:
            required &= pl.col("level") == "/".join(panel._hierarchy.levels[-1])
        rows = future.filter(required & pl.col(column).is_null())
        missing_values.append(rows.select(*idx, pl.lit(column).alias("column")))
    return pl.concat(missing_values).sort(*idx, "column").collect()


def future_grid(panel: Panel, h: int, reports: Sequence[pl.DataFrame]) -> pl.DataFrame:
    """Reuse fitted keys for a common integer cutoff, otherwise build the panel's grid."""
    if not reports or not isinstance(panel.cutoff, int) or not panel.dtype.is_integer():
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
