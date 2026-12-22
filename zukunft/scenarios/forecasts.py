"""Predict or simulate each named scenario using the same fitted parameters."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, Unpack, overload

import polars as pl

from zukunft.forecaster import Fitted
from zukunft.frames import Frame
from zukunft.frames.output import finish
from zukunft.panel import Length, steps

from .edits import Scenarios, edit_panel

if TYPE_CHECKING:
    from zukunft.uncertainty.sampling import Dependence, ErrorDistribution


class Sampling(TypedDict, total=False):
    """Path generation options shared by every scenario."""

    dependence: Dependence
    errors: ErrorDistribution


def run_scenarios(
    f: Fitted,
    s: Scenarios,
    h: Length | None,
    models: Sequence[str] | None,
    sink: Path | str | None,
    *,
    where: pl.Expr | None,
    quantiles: Sequence[float] | None = None,
    n: int | None = None,
    seed: int | None = None,
    **kwargs: Unpack[Sampling],
) -> Frame:
    """Run each scenario, retaining member models only while forecasting."""
    horizon = f.h if h is None else steps(h, f.panel.freq)
    if models is not None:
        f = f._select_models(models)
    if not s:
        raise ValueError("Provide at least one named scenario")

    results = []
    for label, edits in s.items():
        edited = edit_panel(f, edits, horizon, models) if edits else None
        if n is None:
            pred = f.predict(h=horizon, data=edited, quantiles=quantiles, where=where)
        else:
            pred = f.sample(n, h=horizon, data=edited, seed=seed, where=where, **kwargs)
        if models is not None:
            pred = pred.filter(pl.col("model").is_in(models))
        results.append(pred.with_columns(scenario=pl.lit(label, pl.Categorical)))
    return finish(pl.concat(results), f.panel, sink)


@overload
def predict(
    fitted: Fitted,
    s: Scenarios,
    h: Length | None = None,
    quantiles: Sequence[float] | None = None,
    *,
    models: Sequence[str] | None = None,
    where: pl.Expr | None = None,
    sink: None = None,
) -> pl.DataFrame: ...
@overload
def predict(
    fitted: Fitted,
    s: Scenarios,
    h: Length | None = None,
    quantiles: Sequence[float] | None = None,
    *,
    models: Sequence[str] | None = None,
    where: pl.Expr | None = None,
    sink: str | Path | None = None,
) -> Frame: ...
def predict(
    fitted: Fitted,
    s: Scenarios,
    h: Length | None = None,
    quantiles: Sequence[float] | None = None,
    *,
    models: Sequence[str] | None = None,
    where: pl.Expr | None = None,
    sink: str | Path | None = None,
) -> Frame:
    """Forecast each named edit using the same fitted parameters.

    Parameters
    ----------
    fitted
        Fitted procedure reused across all scenarios.
    s
        Mapping from scenario names to proposed edits of known or static columns.
    h
        Forecast horizon in steps or a duration aligned to the panel frequency.
    quantiles
        Requested quantile probabilities between zero and one.
    models
        Model names to include. Each must use the edited columns.
    where
        Optional predicate over keys and static columns.
    sink
        Directory for Parquet batches. Supplying a directory returns a lazy scan.

    Returns
    -------
    DataFrame or LazyFrame
        Forecasts labelled by scenario, or a scan of the files written to sink.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> s = {'base': {}}
    >>> zk.scenarios.predict(f, s)['scenario'].to_list()
    ['base', 'base']
    """
    return run_scenarios(fitted, s, h, models, sink, quantiles=quantiles, where=where)


@overload
def sample(
    fitted: Fitted,
    s: Scenarios,
    n: int,
    h: Length | None = None,
    seed: int | None = None,
    *,
    models: Sequence[str] | None = None,
    where: pl.Expr | None = None,
    sink: None = None,
    **kwargs: Unpack[Sampling],
) -> pl.DataFrame: ...
@overload
def sample(
    fitted: Fitted,
    s: Scenarios,
    n: int,
    h: Length | None = None,
    seed: int | None = None,
    *,
    models: Sequence[str] | None = None,
    where: pl.Expr | None = None,
    sink: str | Path | None = None,
    **kwargs: Unpack[Sampling],
) -> Frame: ...
def sample(
    fitted: Fitted,
    s: Scenarios,
    n: int,
    h: Length | None = None,
    seed: int | None = None,
    *,
    models: Sequence[str] | None = None,
    where: pl.Expr | None = None,
    sink: str | Path | None = None,
    **kwargs: Unpack[Sampling],
) -> Frame:
    """Use shared random draws across scenarios.

    Parameters
    ----------
    fitted
        Fitted procedure reused across all scenarios.
    s
        Mapping from scenario names to proposed edits of known or static columns.
    n
        Number of paths per scenario.
    h
        Forecast horizon in steps or a duration aligned to the panel frequency.
    seed
        Seed shared across scenarios so paths can be compared.
    models
        Model names to include. Each must use the edited columns.
    where
        Optional predicate over keys and static columns.
    sink
        Directory for Parquet batches. Supplying a directory returns a lazy scan.
    kwargs
        Additional sampling options such as dependence and errors.

    Returns
    -------
    DataFrame or LazyFrame
        Paths labelled by sample and scenario, or a scan of files written to sink.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> s = {'base': {}}
    >>> zk.scenarios.sample(f, s, n=3).height
    6
    """
    return run_scenarios(fitted, s, h, models, sink, n=n, seed=seed, where=where, **kwargs)
