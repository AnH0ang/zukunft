"""Capabilities and interfaces for third-party forecasting models."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, Self

import polars as pl
from attrs import evolve, frozen

from .batches import Batch


@frozen
class Capabilities:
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

    def replace(self, **changes: bool) -> Self:
        """Return a copy with the named settings changed."""
        return evolve(self, **changes)


class HasCapabilities(Protocol):
    """Models may provide capabilities through a field or a property."""

    # Do not install a descriptor on subclasses that set the field in __init__.
    if TYPE_CHECKING:

        @property
        def capabilities(self) -> Capabilities:
            """Return the model's declared capabilities."""
            ...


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
    ...         return batch.frame.group_by(r.keys).tail(h).select(*r.keys, r.time, pl.lit(state).alias('pred'))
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
