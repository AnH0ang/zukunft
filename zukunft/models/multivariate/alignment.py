"""Convert a panel of synchronous series to matrices in key and time order."""

from __future__ import annotations

import numpy as np
import polars as pl
from attrs import frozen

from zukunft.panel import Panel


@frozen(eq=False)
class Aligned:
    """Historical targets, shared regressors and the dates eligible as training labels."""

    keys: pl.DataFrame
    time: pl.Series
    y: np.ndarray
    x: np.ndarray
    eligible: np.ndarray

    def rows(self, lags: int) -> np.ndarray:
        """Find complete windows without collapsing time across missing observations."""
        if lags >= len(self.y):
            raise ValueError("Too few observations for the requested lags")
        finite = np.isfinite(self.y).all(axis=1)
        complete = np.lib.stride_tricks.sliding_window_view(finite, lags + 1).all(axis=1)
        return np.flatnonzero(complete & self.eligible[lags:]) + lags


def ordered_rows(panel: Panel, known: tuple[str, ...], h: int) -> pl.DataFrame:
    """Select training rows and exact future grid dates in key and time order."""
    if len(set(known)) != len(known) or set(known) - set(panel.known):
        raise ValueError("known= requires distinct names declared in panel.known")
    panel = panel.as_of(None)
    flag = pl.col("_zk_flag") if "_zk_flag" in panel.frame.collect_schema() else pl.lit(False)
    ids = [*panel.keys, panel.time]
    source = panel.with_cutoff().select(
        *ids, panel.target, *known, "cutoff", flag.alias("_zk_flag")
    )
    rows = source.filter(pl.col(panel.time) <= pl.col("cutoff"))
    if h:
        # An off-grid future observation can have the same integer step as a forecast date.
        future = panel.future(h).select(*ids, "cutoff")
        if known:
            future = future.join(source.select(*ids, *known), on=ids, how="left", nulls_equal=True)
        rows = pl.concat([rows, future], how="diagonal")
    return rows.sort(ids).collect()


def aligned(panel: Panel, known: tuple[str, ...] = (), h: int = 0) -> Aligned:
    """Read aligned history and h steps of shared regressors on the forecast grid."""
    frame = ordered_rows(panel, known, h)
    keys = frame.select(panel.keys).unique(maintain_order=True)
    k = len(keys)
    if k < 2:
        raise ValueError("Multivariate models require at least two series")
    groups = frame.partition_by(panel.keys, maintain_order=True)
    time = groups[0][panel.time]
    n = len(time) - h
    if n < 1 or any(
        not time.equals(group[panel.time]) or group["cutoff"][0] != time[n - 1] for group in groups
    ):
        raise ValueError("Multivariate models require aligned dates and one common cutoff")

    y = frame[panel.target].cast(pl.Float64).to_numpy().reshape(k, -1).T[:n]
    eligible = ~frame["_zk_flag"].fill_null(False).to_numpy().reshape(k, -1).any(axis=0)[:n]
    x = np.empty((len(time), len(known)))
    for i, name in enumerate(known):
        if not frame.schema[name].is_numeric():
            raise ValueError(f"Known regressor {name!r} must be numeric")
        values = frame[name].cast(pl.Float64).to_numpy().reshape(k, -1)
        if not np.isfinite(values).all() or not (values == values[0]).all():
            raise ValueError(f"Known regressor {name!r} must be finite and shared by all series")
        x[:, i] = values[0]
    return Aligned(keys, time, y, x, eligible)
