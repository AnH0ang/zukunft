"""Compute rolling target scales relative to the forecast origin."""

from __future__ import annotations

import polars as pl

from zukunft.panel import Panel


def rolling_source(panel: Panel) -> tuple[str, int] | None:
    """Find the raw target column and window length recorded by a rolling scale."""
    for name in panel.frame.collect_schema():
        if name.startswith("_zk_mean_abs_"):
            return name, int(name.rsplit("_", 1)[1])
    return None


def rolling_scale(
    panel: Panel, source: str, n: int, step: int, *, ordered: bool = False
) -> pl.Expr:
    """Use the mean absolute value at each origin, falling back to one if empty or zero."""
    avg = (
        pl.col(source)
        .abs()
        .shift(step)
        .rolling_mean(n, min_samples=1)
        .over(panel.keys, order_by=None if ordered else panel.time)
    )
    return pl.when(avg > 0).then(avg).otherwise(1.0)


def rebase(panel: Panel, step: int) -> Panel:
    """Adjust row-wise target scales to the forecast origin of a direct model."""
    if step == 1:
        return panel
    source = rolling_source(panel)
    if source is None:
        return panel
    col, n = source
    y = pl.col(col) / rolling_scale(panel, col, n, step)
    return panel.replace(frame=panel.frame.with_columns(y.alias(panel.target)))
