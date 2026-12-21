"""Immutable specifications and interfaces for third-party forecasting models."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, Self, cast

import polars as pl

from .batches import Batch


class Spec:
    """Immutable specification mixin."""

    def replace(self, **changes: Any) -> Self:
        """Return a copy with the named settings changed."""
        return dataclasses.replace(cast(Any, self), **changes)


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
