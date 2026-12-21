"""Resolve model inputs and read batches of complete series."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import polars as pl

from .panel import Panel
from .utils import batch_size


def inputs(model: Any, panel: Panel) -> tuple[str, ...]:
    """Resolve the columns a model consumes from a panel."""
    if hasattr(model, "inputs"):
        return model.inputs(panel)
    cap = model.capabilities
    return (
        panel.target,
        *(panel.static if cap.static else ()),
        *(panel.known if cap.known else ()),
        *(panel.observed if cap.observed else ()),
    )


def training_rows(panel: Panel, cols: tuple[str, ...]) -> pl.LazyFrame:
    """Select unflagged observations through each series cutoff."""
    lf = panel.with_cutoff().filter(pl.col(panel.time) <= pl.col("cutoff"))
    if "_zk_flag" in lf.collect_schema():
        lf = lf.filter(~pl.col("_zk_flag").fill_null(False))
    return lf.select(*panel.keys, panel.time, *cols)


def history(panel: Panel, cols: tuple[str, ...]) -> pl.DataFrame:
    """Collect training observations in series and time order."""
    return training_rows(panel, cols).sort(*panel.keys, panel.time).collect()


def restrict(panel: Panel, keys: pl.DataFrame | None) -> Panel:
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
