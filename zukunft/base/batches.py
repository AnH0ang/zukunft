"""Read and partition complete series for model training and prediction."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import TYPE_CHECKING, Protocol, TypeIs

import numpy as np
import polars as pl
from attrs import field, frozen

if TYPE_CHECKING:
    from ..panel import Panel, Roles
    from .contracts import HasCapabilities


@frozen
class Batch:
    """One complete set of series with their column declaration.

    Parameters
    ----------
    frame
        Rows for one or more complete series.
    roles
        Resolved column names from the panel.

    Returns
    -------
    Batch
        A training or inference batch.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> batch = zk.Batch(d.panel.frame.collect(), d.panel.roles)
    >>> batch.windows(12, 1)[0].shape
    (132, 12)
    """

    frame: pl.DataFrame = field(eq=id)
    roles: Roles

    def windows(self, context: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """Return past and future target windows without crossing series boundaries."""
        if min(context, h) < 1:
            raise ValueError("windows requires positive context and h")
        r = self.roles
        data = self.frame.sort([*r.keys, r.time])
        chunks = [
            np.lib.stride_tricks.sliding_window_view(g[r.target].to_numpy(), context + h)
            for g in data.partition_by(r.keys)
            if len(g) >= context + h
        ]
        w = np.concatenate(chunks) if chunks else np.empty((0, context + h))
        return w[:, :context], w[:, context:]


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
    for start, end in zip(cuts, cuts[1:], strict=False):
        yield frame.slice(start, end - start)


class HasInputs(Protocol):
    """A model that declares which panel columns it reads."""

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Return the input column names in model order."""
        ...


def _declares_inputs(model: HasInputs | HasCapabilities) -> TypeIs[HasInputs]:
    return hasattr(model, "inputs")


def inputs(model: HasInputs | HasCapabilities, panel: Panel) -> tuple[str, ...]:
    """Resolve the columns a model consumes from a panel."""
    if _declares_inputs(model):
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
