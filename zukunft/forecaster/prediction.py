"""Align model outputs with the forecast grid and prepare rows for delivery."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from zukunft.frames import qcols
from zukunft.frames.batches import subset

if TYPE_CHECKING:
    from zukunft.panel import Panel


def align(
    name: str,
    frames: list[pl.DataFrame],
    future: pl.DataFrame,
    ids: list[str],
    values: list[str],
) -> pl.DataFrame:
    """Attach the origin and step, joining only when the model changed the row order."""
    raw = pl.concat(frames, how="vertical_relaxed")
    if len(raw) == len(future) and future.select(ids).equals(raw.select(ids)):
        result = raw.hstack(future.select("cutoff", "step"))
    else:
        result = future.join(raw, on=ids, nulls_equal=True, validate="1:1")
    if any(column not in result for column in values):
        raise ValueError(f"{name} did not return the requested columns {values}")
    return result.select(
        *ids,
        pl.lit(name, dtype=pl.Categorical).alias("model"),
        "cutoff",
        pl.col("step").cast(pl.UInt32),
        pl.col(*values).cast(pl.Float64),
    )


def empty(future: pl.DataFrame, ids: list[str], values: list[str]) -> pl.DataFrame:
    """Keep the forecast schema when all series were skipped or filtered out."""
    return future.head(0).select(
        *ids,
        pl.lit(None, dtype=pl.Categorical).alias("model"),
        "cutoff",
        "step",
        *(pl.lit(None, dtype=pl.Float64).alias(name) for name in values),
    )


def order_quantiles(pred: pl.DataFrame) -> pl.DataFrame:
    """Prevent crossing quantiles after calibration and adjustments."""
    columns = qcols(pred)
    if len(columns) < 2:
        return pred
    ordered = pl.concat_list(columns).list.sort()
    return pred.with_columns(ordered.list.get(i).alias(name) for i, name in enumerate(columns))


def select_series(pred: pl.DataFrame, panel: Panel, where: pl.Expr | None) -> pl.DataFrame:
    """Filter after any cross-series calculations and put hierarchy labels last."""
    if where is not None:
        selected = subset(panel, where).frame.select(panel.keys).unique().collect()
        pred = pred.join(selected, on=panel.keys, how="semi", nulls_equal=True)
    if "level" in pred:
        pred = pred.select(pl.exclude("level"), pl.col("level").cast(pl.Categorical))
    return pred
