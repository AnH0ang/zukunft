"""Index, partition and validate tabular training and prediction frames."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np
import polars as pl

from zukunft.features import Feature, featurize, iter_features, lag_names, rolling_source
from zukunft.features.plan import reusable_expr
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


def forecast_positions(grid: pl.DataFrame, plan: Mapping[int, list[int]]) -> dict[int, pl.Series]:
    """Scan history once, then select rows for each contiguous Direct block."""
    steps = grid["__step"]
    future = (steps > 0).arg_true()
    offsets = steps.gather(future)
    return {
        clamp: future.filter(offsets == clamp if len(block) == 1 else offsets.is_in(block))
        for clamp, block in plan.items()
    }


def shared_features(
    panel: Panel, features: Sequence[Feature], names: tuple[str, ...], plan: Mapping[int, list[int]]
) -> pl.DataFrame | None:
    """Evaluate the columns that stay fixed across Direct blocks on this grid."""
    if len(plan) < 2 or rolling_source(panel) is not None:
        return None

    # A lag can be shared only if even the last block reads its original
    # distance. Derived features can then depend on any earlier fixed column.
    last = max(plan)
    fixed = {
        name: pl.col(name)
        for name, (column, k) in lag_names(features).items()
        if k >= last + panel.delay.get(column, 0)
    }
    available = {*panel.keys, panel.time, *panel.known, *panel.static, *fixed}
    for expr, scope in iter_features(features):
        if scope is not None:
            break
        if expr.meta.is_column() or not available.issuperset(expr.meta.root_names()):
            continue
        if not reusable_expr(expr):
            continue
        fixed[expr.meta.output_name()] = expr
        available.add(expr.meta.output_name())
    # Keep only estimator inputs. Polars can prune unneeded source lags and
    # excluded expressions, as it does for a single-block training matrix.
    outputs = [name for name in names if name in fixed]
    if not outputs:
        return None
    matrix = featurize(panel, tuple(fixed.values()), ordered=True).select(outputs)
    return matrix.collect(engine="in-memory")


def validate_finite(frame: pl.DataFrame, names: Sequence[str]) -> None:
    """Reject NaN and infinite floating-point inputs while preserving nulls."""
    columns = [col for name in names if (col := frame[name]).dtype.is_float()]
    if any(col.null_count() or col.n_chunks() > 1 for col in columns):
        # Check all chunks and validity masks in one parallel reduction.
        floats = pl.col([col.name for col in columns])
        valid = all(frame.select(floats.is_finite().all()).row(0))
    else:
        # Dense columns already have a zero-copy NumPy view.
        valid = all(np.isfinite(col.to_numpy()).all() for col in columns)
    if not valid:
        raise ValueError(
            "A feature or target is not finite, check transforms and feature expressions"
        )
