"""Read and partition complete series for model training and prediction."""

from __future__ import annotations

import os
from collections.abc import Iterator
from itertools import pairwise
from typing import TYPE_CHECKING

import polars as pl

if TYPE_CHECKING:
    from zukunft.panel import Panel

    from . import Frame


def batch_size() -> int:
    """Read the maximum number of series to process together."""
    n = int(os.getenv("ZUKUNFT_BATCH_SIZE", "4096"))
    if n < 1:
        raise ValueError("ZUKUNFT_BATCH_SIZE must be a positive number of series")
    return n


def series_batches(frame: pl.DataFrame, panel: Panel) -> Iterator[pl.DataFrame]:
    """Split a sorted frame at key boundaries, keeping each series together."""
    size = batch_size()
    starts = frame.select(pl.struct(*panel.keys).is_first_distinct().arg_true()).to_series()
    cuts = [0, *starts[size::size].to_list(), len(frame)]
    for start, end in pairwise(cuts):
        yield frame.slice(start, end - start)


def training_rows(panel: Panel, cols: tuple[str, ...]) -> pl.LazyFrame:
    """Select unflagged observations through each series cutoff."""
    lf = panel.with_cutoff().filter(pl.col(panel.time) <= pl.col("cutoff"))
    if "_zk_flag" in lf.collect_schema():
        lf = lf.filter(~pl.col("_zk_flag").fill_null(False))
    return lf.select(*panel.keys, panel.time, *cols)


def history(panel: Panel, cols: tuple[str, ...]) -> pl.DataFrame:
    """Collect training observations in series and time order."""
    return training_rows(panel, cols).sort(*panel.keys, panel.time).collect()


def restrict(panel: Panel, keys: Frame | None) -> Panel:
    """Limit a panel to the supplied series keys."""
    if keys is None:
        return panel
    return panel.replace(
        frame=panel.frame.join(keys.lazy(), on=panel.keys, how="semi", nulls_equal=True)
    )


def partitions(panel: Panel) -> Iterator[Panel]:
    """Yield batches of complete series in key order."""
    size = batch_size()
    keys = panel.frame.select(panel.keys).unique().sort(panel.keys).collect()
    if len(keys) <= size:
        yield panel
        return
    for part in keys.iter_slices(size):
        yield restrict(panel, part)


def subset(panel: Panel, where: pl.Expr | None) -> Panel:
    """Filter complete series by key or static columns."""
    if where is None:
        return panel
    if not set(where.meta.root_names()) <= set((*panel.keys, *panel.static)):
        raise ValueError("where must reference only keys and static columns")
    keys = panel.frame.filter(where).select(*panel.keys).unique()
    return restrict(panel, keys)
