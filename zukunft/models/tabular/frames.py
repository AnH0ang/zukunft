"""Index, partition and validate tabular training and prediction frames."""

from __future__ import annotations

from collections.abc import Hashable, Sequence

import numpy as np
import polars as pl

from zukunft.panel import Panel, steps

type GroupKey = tuple[Hashable, ...]


def positive_steps(value: int | str, freq: str) -> int:
    """Convert a positive length to whole steps at the panel frequency."""
    n = steps(value, freq)
    if n < 1:
        raise ValueError(f"{value!r} must span one or more steps")
    return n


def pooled_groups(panel: Panel, by: Sequence[str], min_series: int) -> set[GroupKey]:
    """Find groups with too few series to train their own estimator."""
    if not by or min_series == 1:
        return set()
    counts = panel.frame.group_by(by).agg(pl.struct(panel.keys).n_unique().alias("_n"))
    return set(counts.filter(pl.col("_n") < min_series).select(by).collect().iter_rows())


def partition_groups(
    df: pl.DataFrame, by: Sequence[str], merged: set[GroupKey]
) -> dict[GroupKey, pl.DataFrame]:
    """Split rows by estimator group and pool the undersized groups."""
    if not by:
        return {(): df}
    groups = df.partition_by(list(by), as_dict=True, maintain_order=True)
    small = [groups.pop(k) for k in tuple(groups) if k in merged]
    if small:
        groups[()] = pl.concat(small)
    return groups


def training_grid(panel: Panel, h: int) -> pl.DataFrame:
    """Materialize a time-ordered grid through the requested horizon."""
    # Direct horizons and recursive lookback checks can reuse an
    # ordered source. Each model recomputes its own scale and features.
    columns = [*panel.keys, panel.time, panel.target, *panel.static, *panel.known, *panel.observed]
    if panel.weight:
        columns.append(panel.weight)
    columns.extend(c for c in panel.frame.collect_schema() if c.startswith("_zk_"))
    fields = list(dict.fromkeys([*columns, "__step"]))
    # Multi-horizon fits already need a materialized grid. Check the original
    # order once here to avoid sorting a wide, ordered history in every fold.
    grid = panel.indexed(sort=False).select(fields).filter(pl.col("__step") <= h).collect()
    key = panel.keys[0]
    t = pl.col(panel.time)
    if (
        len(panel.keys) == 1
        and grid[key].is_sorted()
        and grid[panel.time].null_count() == 0
        and not grid.select(
            ((t < t.shift()) & pl.col(key).eq_missing(pl.col(key).shift())).any()
        ).item()
    ):
        return grid.set_sorted(key)
    return grid.sort(*panel.keys, panel.time)


def validate_finite(frame: pl.DataFrame, names: Sequence[str]) -> None:
    """Reject NaN and infinite floating-point inputs while preserving nulls."""
    for name in names:
        col = frame[name]
        if not col.dtype.is_float():
            continue
        # A dense estimator column can be checked directly through its
        # zero-copy array. Polars handles validity masks and chunk boundaries.
        if col.null_count() or col.n_chunks() > 1:
            valid = col.is_finite().all()
        else:
            valid = np.isfinite(col.to_numpy()).all()
        if not valid:
            raise ValueError(
                "A feature or target is not finite, check transforms and feature expressions"
            )
