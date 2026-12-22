"""Public protocols and training batches for user-defined forecasting models."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np
import polars as pl
from attrs import field, frozen

from .capabilities import HasCapabilities

if TYPE_CHECKING:
    from zukunft.panel import Roles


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


class LocalModel[State: Mapping[str, object] = dict[str, object]](HasCapabilities, Protocol):
    """One dictionary of Polars-compatible state per series.

    Both methods receive the horizon `h` in steps and the requested `quantiles`
    as probabilities between zero and one, or `None` for point forecasts.
    The covariate frame `X` is `None` when no covariates are available.
    """

    def fit(
        self, y: pl.Series, X: pl.DataFrame | None, /, *, h: int, quantiles: Sequence[float] | None
    ) -> State:
        """Fit the target history `y` and covariates `X` for one series.

        Return a state dictionary whose names do not overlap the series keys.
        """
        ...

    def predict(
        self,
        state: State,
        X: pl.DataFrame | None,
        /,
        *,
        h: int,
        quantiles: Sequence[float] | None,
    ) -> pl.DataFrame:
        """Predict from the fitted `state` and future covariates `X`.

        Return `h` rows with a `pred` column and any requested quantile columns.
        """
        ...


class GlobalModel[State = object](HasCapabilities, Protocol):
    """A model trained on batches of complete series.

    Both methods receive the horizon `h` in steps and the requested `quantiles`
    as probabilities between zero and one, or `None` for point forecasts.
    """

    def fit(
        self, batches: Iterator[Batch], /, *, h: int, quantiles: Sequence[float] | None
    ) -> State:
        """Iterate over training `batches` and return a shared fitted state."""
        ...

    def predict(
        self, state: State, batch: Batch, /, *, h: int, quantiles: Sequence[float] | None
    ) -> pl.DataFrame:
        """Predict from the fitted `state` and a `batch` of history and future rows.

        Include the series keys and timestamp alongside each prediction.
        """
        ...
