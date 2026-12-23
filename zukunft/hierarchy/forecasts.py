"""Align forecast rows with hierarchy nodes for reconciliation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Self

import numpy as np
import polars as pl
from attrs import frozen

from zukunft.frames import Frame, collect
from zukunft.frames.batches import training_rows
from zukunft.panel import Panel

from .aggregation import Hierarchy, level_label

if TYPE_CHECKING:
    from scipy.sparse import csr_array

_INCOMPLETE = "reconcile requires every series at every step"


def _nodes(
    frame: pl.DataFrame, keys: Sequence[str], coordinates: Sequence[str], levels: int
) -> pl.DataFrame:
    """Check that the frame contains exactly one row per node and coordinate."""
    nodes = frame.select(keys).unique()
    count = frame.n_unique(subset=coordinates) if coordinates else 1
    if (
        len(nodes) * count != len(frame)
        or frame.select(*keys, *coordinates).is_duplicated().any()
        or nodes["level"].n_unique() != levels
    ):
        raise ValueError(_INCOMPLETE)
    return nodes.sort(keys)


def bottom_up[F: Frame](hier: Hierarchy, pred: F, coordinates: list[str], nonnegative: bool) -> F:
    """Sum bottom forecasts into each parent, keeping lazy inputs lazy."""
    schema = pred.collect_schema()
    dims = hier.dimensions
    keys = [*dims, "level"]
    leaf_level = hier.levels[-1]
    is_leaf = pl.col("level") == level_label(leaf_level)
    if isinstance(pred, pl.DataFrame) and len(pred):
        nodes = _nodes(pred, keys, coordinates, len(hier.levels))
        # Equal node counts can still hide a parent replaced by an unrelated node.
        expected = (
            hier.links(nodes.lazy().filter(is_leaf))
            .select(keys)
            .with_columns(pl.col("level").cast(schema["level"]))
            .unique()
            .sort(keys)
            .collect()
        )
        if not expected.equals(nodes):
            raise ValueError(_INCOMPLETE)

    leaves = pred.lazy().filter(is_leaf)
    if nonnegative:
        leaves = leaves.with_columns(pl.col("pred").clip(0))
    frames = []
    for level in hier.levels:
        by = dims if level == leaf_level else level
        label = pl.lit(level_label(level), dtype=schema["level"]).alias("level")
        absent = [pl.lit(None, dtype=schema[c]).alias(c) for c in dims if c not in by]
        totals = (
            leaves.group_by([*by, *coordinates])
            .agg(pl.col("pred").sum())
            .with_columns(label, *absent)
            .select(*keys, *coordinates, "pred")
        )
        frames.append(totals)
    result = (
        pred.lazy()
        .drop("pred")
        .join(
            pl.concat(frames),
            on=[*keys, *coordinates],
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )
        .select(schema.names())
    )
    return collect(pred, result)


def historical_totals(
    hier: Hierarchy,
    history: Panel,
    level_dtype: pl.DataType,
    *,
    average_within: tuple[str, ...] | None = None,
) -> pl.DataFrame:
    """Sum historical leaf values or average their shares of each period's total."""
    data = training_rows(history, (history.target,)).filter(
        pl.col("level") == level_label(hier.levels[-1])
    )
    target = pl.col(history.target)
    if average_within is None:
        weights = target.sum()
    else:
        total = target.sum().over(*average_within, history.time)
        # A period with zero demand gives no information about relative shares.
        data = data.with_columns(pl.when(total != 0).then(target / total).alias("_share"))
        weights = pl.col("_share").mean().fill_null(0.0)
    return (
        data.group_by(*hier.dimensions, "level")
        .agg(weights.alias("_total"))
        .with_columns(pl.col("level").cast(level_dtype))
        .collect()
    )


@frozen(eq=False)
class SummingMatrix:
    """Sparse node-by-leaf membership matrix and its matching row and column keys."""

    keys: tuple[str, ...]
    nodes: pl.DataFrame
    leaves: pl.DataFrame
    matrix: csr_array

    @classmethod
    def from_frame(cls, hier: Hierarchy, frame: pl.DataFrame, coordinates: list[str]) -> Self:
        """Assign one row per node and one column per bottom series."""
        from scipy.sparse import csr_array

        keys = (*hier.dimensions, "level")
        nodes = _nodes(frame, keys, coordinates, len(hier.levels)).with_row_index("_i")
        bottom = hier.levels[-1]
        leaves = nodes.filter(pl.col("level") == level_label(bottom))
        lookup = leaves.select(pl.col(c).alias(f"bottom_{c}") for c in bottom)
        links = (
            hier.links(leaves.lazy())
            .with_columns(pl.col("level").cast(nodes.schema["level"]))
            .collect()
            .join(nodes, on=keys, nulls_equal=True)
            .join(lookup.with_row_index("_j"), on=lookup.columns, nulls_equal=True)
        )
        rows = links["_i"].to_numpy()
        columns = links["_j"].to_numpy()
        matrix = csr_array((np.ones(len(links)), (rows, columns)), shape=(len(nodes), len(leaves)))
        if (matrix.sum(0) != len(hier.levels)).any() or not matrix.sum(1).all():
            raise ValueError(_INCOMPLETE)
        return cls(keys, nodes, leaves, matrix)

    def rows(self, level: Sequence[str]) -> np.ndarray:
        """Return the matrix row numbers for one hierarchy level."""
        return self.nodes.filter(pl.col("level") == level_label(level))["_i"].to_numpy()
