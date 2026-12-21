"""Extension points for third-party forecasting models."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import polars as pl

from .utils import Spec

if TYPE_CHECKING:
    from .panel import Panel, Roles

__all__ = ["Batch", "Capabilities", "LocalModel", "GlobalModel", "kernel"]


@dataclass(frozen=True)
class Capabilities(Spec):
    """Declare supported roles and what must be fixed at training time.

    Parameters
    ----------
    local
        Train separately on each series.
    static
        Whether the model reads fixed attributes.
    known
        Whether the model reads covariates supplied in advance.
    observed
        Whether the model reads historical covariates.
    quantiles
        Whether the model can return native quantiles.
    sampling
        Whether the model can draw native sample paths.
    requires_h
        Whether the horizon must be fixed at training time.
    requires_quantiles
        Whether the quantile levels must be fixed at training time.

    Returns
    -------
    Capabilities
        Model contract for the forecaster.

    Examples
    --------
    >>> import zukunft as zk
    >>> zk.Capabilities(local=True, requires_h=False).local
    True
    """

    local: bool = False
    static: bool = True
    known: bool = True
    observed: bool = True
    quantiles: bool = False
    sampling: bool = False
    requires_h: bool = True
    requires_quantiles: bool = False


@dataclass(frozen=True)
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

    frame: pl.DataFrame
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


class LocalModel(Protocol):
    """One dictionary of Polars-compatible state per series.

    Parameters
    ----------
    y : pl.Series
        Target history for one series.
    X : pl.DataFrame | None
        Optional frame of available covariates.
    h : int
        Forecast horizon resolved to a whole number of steps.
    quantiles : Sequence[float] | None
        Requested quantile probabilities between zero and one.

    Returns
    -------
    dict or DataFrame
        Fit returns one state record. Predict returns one row per future time.

    Examples
    --------
    >>> import zukunft as zk
    >>> class Last(zk.LocalModel):
    ...     capabilities = zk.Capabilities(local=True)
    ...     def fit(self, y, X, *, h, quantiles):
    ...         return {'last': y[-1]}
    ...     def predict(self, state, X, *, h, quantiles):
    ...         return pl.DataFrame({'pred': [state['last']] * h})
    >>> zk.testing.check_model(Last())
    """

    capabilities: Capabilities

    def fit(
        self, y: pl.Series, X: pl.DataFrame | None, *, h: int, quantiles: Sequence[float] | None
    ) -> dict[str, Any]:
        """Estimate one series and return its state as named values."""
        ...

    def predict(
        self,
        state: dict[str, Any],
        X: pl.DataFrame | None,
        *,
        h: int,
        quantiles: Sequence[float] | None,
    ) -> pl.DataFrame:
        """Return one prediction per future step for this series."""
        ...


class GlobalModel(Protocol):
    """A model trained on batches of complete series.

    Parameters
    ----------
    batches : Iterator[Batch]
        Iterator of complete batches for training.
    batch : Batch
        A panel batch including future rows for prediction.
    h : int
        Forecast horizon resolved to a whole number of steps.
    quantiles : Sequence[float] | None
        Requested quantile probabilities between zero and one.

    Returns
    -------
    object or DataFrame
        Fitting returns a payload. Prediction includes series keys and time.

    Examples
    --------
    >>> import zukunft as zk
    >>> class Average(zk.GlobalModel):
    ...     capabilities = zk.Capabilities()
    ...     def fit(self, batches, *, h, quantiles):
    ...         return pl.concat([b.frame[b.roles.target] for b in batches]).mean()
    ...     def predict(self, state, batch, *, h, quantiles):
    ...         r = batch.roles
    ...         return batch.frame.group_by(r.keys).tail(h).select(*r.keys, r.time, pl.lit(state).alias('pred'))
    >>> zk.testing.check_model(Average())
    """

    capabilities: Capabilities

    def fit(self, batches: Iterator[Batch], *, h: int, quantiles: Sequence[float] | None) -> Any:
        """Learn shared parameters from batches of complete series."""
        ...

    def predict(
        self, state: Any, batch: Batch, *, h: int, quantiles: Sequence[float] | None
    ) -> pl.DataFrame:
        """Return forecasts with key and timestamp columns for each series."""
        ...


@dataclass(frozen=True)
class Kernel(Spec):
    fit: Callable[..., pl.Expr]
    predict: Callable[..., pl.Expr]
    capabilities: Capabilities
    transforms: tuple = ()

    def fit_groups(self, data: pl.DataFrame, panel: Panel, cols: tuple[str, ...]) -> pl.DataFrame:
        """Fit the expression kernel once per series."""
        x = [pl.col(c) for c in cols if c != panel.target]
        return data.group_by(panel.keys).agg(
            self.fit(pl.col(panel.target), x or None).alias("state")
        )

    def predict_groups(
        self, state: pl.DataFrame, future: pl.DataFrame, panel: Panel, cols: tuple[str, ...], h: int
    ) -> pl.DataFrame:
        """Apply the expression kernel to each series and its future inputs."""
        x = [c for c in cols if c != panel.target]
        by_series = future.group_by(panel.keys).agg(pl.col(c).sort_by(panel.time) for c in x)
        state = state.join(by_series, on=panel.keys, nulls_equal=True)
        expr = self.predict(pl.col("state"), h, [pl.col(c) for c in x] or None)
        out = state.sort(panel.keys).select(expr.alias("pred")).explode("pred")
        return future.select(*panel.keys, panel.time).hstack(out)


def kernel(
    *, fit: Callable[..., pl.Expr], predict: Callable[..., pl.Expr], capabilities: Capabilities
) -> Kernel:
    """Register grouped fit and list-valued prediction expressions.

    Parameters
    ----------
    fit
        Aggregation expression that learns one state per series.
    predict
        Expression that expands a state into a list of predictions.
    capabilities
        Declaration of supported inputs and outputs.

    Returns
    -------
    Kernel
        A model specification for the compiled expression path.

    Examples
    --------
    >>> import zukunft as zk
    >>> m = zk.models.kernel(fit=lambda y, x: y.last(),
    ...     predict=lambda state, h, x: pl.concat_list([state] * h),
    ...     capabilities=zk.Capabilities(local=True))
    >>> zk.testing.check_model(m)
    """
    return Kernel(fit, predict, capabilities)


def recency(half_life: int | float) -> pl.Expr:
    """Return exponentially decaying weights relative to the cutoff.

    Parameters
    ----------
    half_life
        Number of time steps after which a weight halves.

    Returns
    -------
    Expr
        Row weight relative to the forecast cutoff.

    Examples
    --------
    >>> import zukunft as zk
    >>> pl.DataFrame({'__step': [-7, 0]}).select(zk.recency(7)).to_series().to_list()
    [0.5, 1.0]
    """
    if half_life <= 0:
        raise ValueError("recency requires a positive half_life")
    return pl.lit(2.0).pow(pl.col("__step") / half_life)
