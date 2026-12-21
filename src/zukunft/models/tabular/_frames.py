"""Index, partition and validate tabular training and prediction frames."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import polars as pl

from ...panel import Panel, steps


def _names(names: Sequence[str] | None) -> tuple[str, ...]:
    return (names,) if isinstance(names, str) else tuple(names or ())


def _id(p: Panel) -> list[str]:
    return [*p.keys, p.time]


def _positive(value: int | str, freq: str) -> int:
    n = steps(value, freq)
    if n < 1:
        raise ValueError(f"{value!r} must span one or more steps")
    return n


def _groups(
    df: pl.DataFrame, by: Sequence[str], merged: set[tuple[Any, ...]]
) -> dict[tuple[Any, ...], pl.DataFrame]:
    if not by:
        return {(): df}
    groups = df.partition_by(list(by), as_dict=True, maintain_order=True)
    small = [groups.pop(k) for k in tuple(groups) if k in merged]
    if small:
        groups[()] = pl.concat(small)
    return groups


def _training_grid(panel: Panel, h: int) -> pl.DataFrame:
    # Direct horizons and recursive lookback checks can reuse an
    # ordered source. Each model recomputes its own scale and features.
    columns = [*_id(panel), panel.target, *panel.static, *panel.known, *panel.observed]
    if panel.weight:
        columns.append(panel.weight)
    columns.extend(c for c in panel.frame.collect_schema() if c.startswith("_zk_"))
    fields = list(dict.fromkeys([*columns, "__step"]))
    # Multi-horizon fits already need a materialized grid. Check the original
    # order once here to avoid sorting a wide, ordered history in every fold.
    grid = panel._indexed(sort=False).select(fields).filter(pl.col("__step") <= h).collect()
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


def _clean(frame: pl.DataFrame, names: Sequence[str]) -> None:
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
