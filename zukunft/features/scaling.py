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
    window = pl.col(source).abs().shift(step).rolling_mean(n, min_samples=1)
    if ordered:
        # Contiguous series emit exactly one result per input row.
        avg = window.over(panel.keys, mapping_strategy="explode")
    else:
        avg = window.over(panel.keys, order_by=panel.time)
    # A conditional referencing the window twice computes it twice.
    # Normalize nonpositive and missing divisors on the single result.
    return avg.clip(lower_bound=0).replace(0, 1).fill_null(1.0)


def rebase(panel: Panel, step: int, *, ordered: bool = False) -> Panel:
    """Adjust row-wise target scales to the forecast origin of a direct model."""
    if step == 1:
        return panel
    source = rolling_source(panel)
    if source is None:
        return panel
    col, n = source
    y = pl.col(col) / rolling_scale(panel, col, n, step, ordered=ordered)
    return panel.replace(frame=panel.frame.with_columns(y.alias(panel.target)))
