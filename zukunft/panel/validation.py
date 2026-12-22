"""Check historical coverage, regularity and static attributes per series."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from .frequency import Cutoff, parse_duration

if TYPE_CHECKING:
    from .core import Panel


def validate(panel: Panel) -> pl.DataFrame:
    """Use contiguous spans when proven, otherwise count distinct timestamp slots."""
    report = _contiguous_report(panel)
    if report is None:
        report = _history_report(panel)

    last = pl.col("last_target")
    return (
        report.select(
            *panel.keys,
            last,
            "length",
            "duplicates",
            "varying_static",
            "null_time",
            pl.col("gaps", "off_grid").fill_null(0),
            (pl.col("length") < 2).alias("short"),
            (last < last.max()).fill_null(True).alias("lagging"),
        )
        .sort(panel.keys)
        .collect()
    )


def _history_report(panel: Panel) -> pl.LazyFrame:
    time = pl.col(panel.time)
    history = panel.with_cutoff().filter((time <= pl.col("cutoff")).fill_null(True))
    size, unit = parse_duration(panel.freq)
    fixed = unit == "i" or (panel.dtype == pl.Date and unit in {"w", "d"})
    width = size * (7 if unit == "w" else 1)
    varying = [pl.col(name).drop_nulls().n_unique() > 1 for name in panel.static]
    report = history.group_by(panel.keys).agg(
        panel._last_target().alias("last_target"),
        pl.col(panel.target).filter(time.is_not_null()).count().alias("length"),
        pl.len().alias("_zk_rows"),
        time.n_unique().alias("_zk_unique"),
        pl.any_horizontal(varying or [pl.lit(False)]).alias("varying_static"),
        time.is_null().any().alias("null_time"),
        *(_fixed_grid(time, width) if fixed else ()),
    )
    distinct = pl.col("_zk_unique")
    report = report.with_columns((pl.col("_zk_rows") - distinct).alias("duplicates"))
    if fixed:
        # Distinct slots keep a duplicate from cancelling an unrelated gap.
        occupied = distinct - pl.col("null_time").cast(pl.UInt32) - pl.col("off_grid")
        return report.with_columns(
            (pl.col("_zk_expected") - occupied).cast(pl.UInt32).alias("gaps")
        )

    index = [*panel.keys, panel.time]
    actual = history.select(index).drop_nulls(panel.time).unique()
    grid = panel.history_grid().drop_nulls(panel.time)
    for left, right, name in ((grid, actual, "gaps"), (actual, grid, "off_grid")):
        counts = (
            left.join(right, how="anti", on=index, nulls_equal=True)
            .group_by(panel.keys)
            .len(name=name)
        )
        report = report.join(counts, on=panel.keys, how="left", nulls_equal=True)
    return report


def _fixed_grid(time: pl.Expr, width: int) -> tuple[pl.Expr, pl.Expr]:
    # Dates and integer indices have fixed-width slots that can be counted
    # without materializing every expected timestamp.
    tick = time.cast(pl.Int64)
    end = pl.col("cutoff").max().cast(pl.Int64)
    expected = (end - tick.min()) // width + 1
    outside = (
        time.filter((tick - tick.min()) % width != 0).n_unique()
        if width > 1
        else pl.lit(0, pl.UInt32)
    )
    return expected.alias("_zk_expected"), outside.alias("off_grid")


def _unit_grid(panel: Panel) -> bool:
    return panel.freq == "1i" or (panel.freq == "1d" and panel.dtype == pl.Date)


def _unit_spans(panel: Panel, frame: pl.LazyFrame, last: Cutoff) -> pl.DataFrame:
    # When each series occupies consecutive rows without gaps, timestamp
    # minus row number stays constant. Fall back to distinct counts otherwise.
    time = pl.col(panel.time)
    cutoff = pl.lit(last).cast(panel.dtype)
    delta = pl.col("_zk_delta")
    return (
        frame.filter((time <= cutoff).fill_null(True))
        .select(*panel.keys, panel.time, panel.target)
        .with_columns((time.cast(pl.Int64) - pl.int_range(pl.len())).alias("_zk_delta"))
        .group_by(panel.keys)
        .agg(
            panel._last_target().alias("last_target"),
            pl.col(panel.target).count().alias("length"),
            time.min().cast(pl.Int64).alias("_start"),
            pl.len().alias("_rows"),
            (time.is_null().any() | (delta.max() != delta.min())).alias("_uncertain"),
        )
        .collect()
    )


def expanding_starts(panel: Panel, last: Cutoff) -> pl.DataFrame | None:
    """Reuse only start times when every prefix of the materialized data is complete."""
    if panel._eager_height is None or panel.static or not _unit_grid(panel):
        return None
    spans = _unit_spans(panel, panel.frame, last)
    end = pl.lit(last).cast(panel.dtype).cast(pl.Int64)
    incomplete = (
        pl.col("_uncertain")
        | (pl.col("length") != pl.col("_rows"))
        | (pl.col("_rows") != end - pl.col("_start") + 1)
    )
    if spans.select(incomplete.any()).item():
        return None
    return spans.select(*panel.keys, "_start")


def _contiguous_report(panel: Panel) -> pl.LazyFrame | None:
    if (
        panel._masked is None
        or panel.static
        or not panel._has_fixed_cutoff
        or not _unit_grid(panel)
    ):
        return None

    cutoff = pl.lit(panel.cutoff).cast(panel.dtype)
    end = cutoff.cast(pl.Int64)
    count = end - pl.col("_start") + 1
    if panel._starts is None:
        observed = _unit_spans(panel, panel._masked, panel.cutoff)
        if observed["_uncertain"].any():
            return None
        report = observed.lazy().with_columns(
            (count - pl.col("_rows")).cast(pl.UInt32).alias("gaps")
        )
    else:
        report = (
            panel._starts.lazy()
            .filter(pl.col("_start") <= end)
            .with_columns(
                cutoff.alias("last_target"),
                count.cast(pl.UInt32).alias("length"),
                pl.lit(0, pl.UInt32).alias("gaps"),
            )
        )
    return report.with_columns(
        pl.lit(0, pl.UInt32).alias("duplicates"),
        pl.lit(False).alias("varying_static"),
        pl.lit(False).alias("null_time"),
        pl.lit(0, pl.UInt32).alias("off_grid"),
    )
