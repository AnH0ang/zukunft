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


class LocalModel[State: Mapping[str, object] = dict[str, object]](HasCapabilities, Protocol):
    """One dictionary of Polars-compatible state per series.

    Both methods receive the horizon `h` in steps and the requested `quantiles`
    as probabilities between zero and one, or `None` for point forecasts.
    The covariate frame `X` is `None` when no covariates are available.

    Examples
    --------
    >>> import zukunft as zk
    >>> class Last(zk.LocalModel[dict[str, float]]):
    ...     capabilities = zk.Capabilities(local=True)
    ...     def fit(self, y, X, *, h, quantiles):
    ...         return {'last': y[-1]}
    ...     def predict(self, state, X, *, h, quantiles):
    ...         return pl.DataFrame({'pred': [state['last']] * h})
    >>> zk.testing.check_model(Last())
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

    Examples
    --------
    >>> import zukunft as zk
    >>> class Average(zk.GlobalModel[float]):
    ...     capabilities = zk.Capabilities()
    ...     def fit(self, batches, *, h, quantiles):
    ...         return pl.concat([b.frame[b.roles.target] for b in batches]).mean()
    ...     def predict(self, state, batch, *, h, quantiles):
    ...         r = batch.roles
    ...         rows = batch.frame.group_by(r.keys).tail(h)
    ...         return rows.select(*r.keys, r.time, pl.lit(state).alias('pred'))
    >>> zk.testing.check_model(Average())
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
