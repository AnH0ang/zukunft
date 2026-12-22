"""Construct historical and future time grids for each series."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from .frequency import Length, frequency_family, offset, parse_duration, step_distance, steps

if TYPE_CHECKING:
    from .core import Panel


def future_rows(panel: Panel) -> pl.LazyFrame:
    """Narrow existing rows to potential future matches when the cutoff is fixed."""
    if panel._has_fixed_cutoff:
        cutoff = pl.lit(panel.cutoff).cast(panel.dtype)
        return panel._unsorted.filter(pl.col(panel.time) > cutoff)
    return panel._unsorted


def add_rows(panel: Panel, grid: pl.LazyFrame, *, future: bool = False) -> Panel:
    """Insert missing grid rows without overwriting existing observations or covariates."""
    index = [*panel.keys, panel.time]
    existing = future_rows(panel) if future else panel._unsorted
    new = grid.select(index).join(existing.select(index), on=index, how="anti", nulls_equal=True)
    if panel.static:
        labels = panel.frame.group_by(panel.keys).agg(
            pl.col(name).sort_by(panel.time).drop_nulls().first() for name in panel.static
        )
        new = new.join(labels, on=panel.keys, how="left", nulls_equal=True)
    return panel.replace(frame=pl.concat([panel.frame, new], how="diagonal").sort(index))


def _grid(panel: Panel, frame: pl.LazyFrame, start: pl.Expr, end: pl.Expr) -> pl.LazyFrame:
    dtype = panel.dtype
    if dtype.is_integer():
        grid = pl.int_ranges(
            start.cast(pl.Int64), end.cast(pl.Int64) + 1, parse_duration(panel.freq)[0]
        )
    elif dtype == pl.Date:
        grid = pl.date_ranges(start, end, panel.freq)
    else:
        assert isinstance(dtype, pl.Datetime)
        grid = pl.datetime_ranges(
            start, end, panel.freq, time_unit=dtype.time_unit, time_zone=dtype.time_zone
        )
    return (
        frame.with_columns(grid.alias(panel.time))
        .explode(panel.time)
        .with_columns(pl.col(panel.time).cast(dtype))
    )


def history_grid(panel: Panel) -> pl.LazyFrame:
    """Build a complete time grid from each series start through its cutoff."""
    limits = (
        panel.with_cutoff()
        .group_by(panel.keys)
        .agg(pl.col(panel.time).min().alias("_zk_start"), pl.col("cutoff").first())
    )
    return _grid(panel, limits, pl.col("_zk_start"), pl.col("cutoff")).select(
        *panel.keys, panel.time
    )


def future_grid(panel: Panel, h: Length) -> pl.LazyFrame:
    """Build the key and time grid for the requested forecast horizon."""
    n = steps(h, panel.freq)
    cut = pl.col("cutoff")
    size, unit = parse_duration(panel.freq)
    if frequency_family(unit) == "months":
        # Use the series' original day as the anchor. Offsetting a February
        # cutoff directly would shift a January 31 series onto March 28.
        origin = pl.col("_zk_origin")
        delta = step_distance(origin, cut, panel.freq, panel.dtype) + pl.col("step")
        period = pl.concat_str(delta * size, pl.lit(unit))
        return (
            panel.with_cutoff()
            .group_by(panel.keys)
            .agg(pl.col(panel.time).min().alias("_zk_origin"), cut.first())
            .with_columns(pl.int_ranges(1, n + 1, dtype=pl.UInt32).alias("step"))
            .explode("step")
            .select(*panel.keys, origin.dt.offset_by(period).alias(panel.time), cut, "step")
            .sort(*panel.keys, panel.time)
        )
    return (
        _grid(panel, panel.cutoffs(), cut, offset(cut, n, panel.freq))
        .filter(pl.col(panel.time) > cut)
        .with_columns(
            pl.col(panel.time).cum_count().over(panel.keys, order_by=panel.time).alias("step")
        )
        .sort(*panel.keys, panel.time)
    )
