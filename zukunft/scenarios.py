"""What-if forecasts on edited future covariates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict, Unpack, overload

import polars as pl
from attrs import evolve

from .base.frames import F, Frame, collect, finish, identity
from .evaluation import with_actual
from .forecaster import Fitted, Forecaster
from .panel import Cutoff, Length, Panel, steps

if TYPE_CHECKING:
    from .forecaster.paths import Dependence, ErrorDistribution

__all__ = ["predict", "sample", "compare", "check", "sweep", "counterfactual"]
Edits = Mapping[str, pl.Expr | float | int | str]
Scenarios = Mapping[str, Edits]


class Sampling(TypedDict, total=False):
    dependence: Dependence
    errors: ErrorDistribution


class Prediction(TypedDict, total=False):
    quantiles: Sequence[float] | None
    models: Sequence[str] | None
    where: pl.Expr | None


def edit_panel(f: Fitted, edits: Edits, h: int, models: Sequence[str] | None) -> Panel:
    panel = f.panel.as_of(None).extend(h)
    inputs = f.spec.inputs(panel)

    def consumes(name: str, col: str) -> bool:
        m = f.spec.models[name]
        if hasattr(m, "members"):
            return any(consumes(n, col) for n in m.members)
        return col in inputs.filter(pl.col("model") == name)["column"].to_list()

    expressions = []
    for col, value in edits.items():
        if col not in (*panel.known, *panel.static):
            raise ValueError(f"scenario edits require a known or static column, got {col}")
        for model in models or f.spec.models:
            if model not in f.spec.models or not consumes(model, col):
                raise ValueError(
                    f"model {model} does not receive {col}. Restrict models= or edit another column"
                )
        expr = value if isinstance(value, pl.Expr) else pl.lit(value)
        expressions.append(
            pl.when(pl.col(panel.time) > pl.col("cutoff"))
            .then(expr.over(panel.keys, order_by=panel.time))
            .otherwise(pl.col(col))
            .alias(col)
        )
    return panel.replace(frame=panel.with_cutoff().with_columns(expressions).drop("cutoff"))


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
    horizon = f.h if h is None else steps(h, f.panel.freq)
    if models is not None:
        if not models or set(models) - set(f.spec.models):
            raise ValueError("models must name fitted models")
        spec = f.spec.replace(models=f.spec.dependencies(models))
        f = evolve(f, spec=spec, _fits={k: v for k, v in f._fits.items() if k in spec.models})
    results = []
    for label, edits in s.items():
        edited = edit_panel(f, edits, horizon, models) if edits else None
        pred = (
            f.predict(h=horizon, data=edited, quantiles=quantiles, where=where)
            if n is None
            else f.sample(n, h=horizon, data=edited, seed=seed, where=where, **kwargs)
        )
        if models is not None:
            pred = pred.filter(pl.col("model").is_in(models))
        results.append(pred.with_columns(scenario=pl.lit(label, pl.Categorical)))
    if not results:
        raise ValueError("Provide at least one named scenario")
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


def compare(pred: F, base: str = "base") -> F:
    """Add the difference from, and ratio to, a baseline scenario.

    Parameters
    ----------
    pred
        Forecasts with a scenario column.
    base
        Scenario used as the reference.

    Returns
    -------
    DataFrame or LazyFrame
        The input frame with delta and ratio columns. A zero baseline yields a null ratio.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> s = {'base': {}}
    >>> zk.scenarios.compare(zk.scenarios.predict(f, s))['delta'].sum()
    0.0
    """
    on = [c for c in identity(pred) if c != "scenario"]
    ref = pred.lazy().filter(pl.col("scenario") == base).select(*on, pl.col("pred").alias("_base"))
    out = pred.lazy().join(
        ref, on=on, how="left", nulls_equal=True, maintain_order="left", validate="m:1"
    )
    return collect(
        pred,
        out.with_columns(
            delta=pl.col("pred") - pl.col("_base"),
            ratio=pl.col("pred") / pl.col("_base").replace(0, None),
        ).drop("_base"),
    )


def check(fitted: Fitted, s: Scenarios, *, models: Sequence[str] | None = None) -> pl.DataFrame:
    """Report the fraction of edited future values outside training support.

    Parameters
    ----------
    fitted
        Fitted procedure reused across all scenarios.
    s
        Mapping from scenario names to proposed edits of known or static columns.
    models
        Models whose input support should be checked.

    Returns
    -------
    DataFrame
        Training range violations by scenario and column.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> s = {'base': {}}
    >>> zk.scenarios.check(f, s).height
    0
    """
    rows = []
    for label, edits in s.items():
        p = edit_panel(fitted, edits, fitted.h, models)
        for col in edits:
            frame = p.indexed()
            train = frame.filter(pl.col("__step") <= 0).select(col).collect()[col].drop_nulls()
            future = (
                frame.filter(pl.col("__step").is_between(1, fitted.h)).select(col).collect()[col]
            )
            inside = (
                future.is_between(train.min(), train.max())
                if train.dtype.is_numeric()
                else future.is_in(train.implode())
            )
            rows.append((label, col, (~inside).mean()))
    return pl.DataFrame(
        rows,
        schema={"scenario": pl.Categorical, "column": pl.String, "outside_share": pl.Float64},
        orient="row",
    )


def sweep(column: str, factors: Sequence[float]) -> dict[str, dict[str, pl.Expr]]:
    """Build a set of multiplicative edits without running any models.

    Parameters
    ----------
    column
        Input column to change.
    factors
        Multipliers for the original values, one per scenario.

    Returns
    -------
    dict
        Named Polars expressions for scenario evaluation.

    Examples
    --------
    >>> import zukunft as zk
    >>> list(zk.scenarios.sweep('price', [0.9, 1.1]))
    ['price_x0.9', 'price_x1.1']
    """
    return {f"{column}_x{factor:g}": {column: pl.col(column) * factor} for factor in factors}


@overload
def counterfactual(
    fc: Forecaster,
    panel: Panel,
    cutoff: Cutoff,
    edits: Edits,
    *,
    h: Length | None = None,
    sink: None = None,
    **kwargs: Unpack[Prediction],
) -> pl.DataFrame: ...
@overload
def counterfactual(
    fc: Forecaster,
    panel: Panel,
    cutoff: Cutoff,
    edits: Edits,
    *,
    h: Length | None = None,
    sink: str | Path | None = None,
    **kwargs: Unpack[Prediction],
) -> Frame: ...
def counterfactual(
    fc: Forecaster,
    panel: Panel,
    cutoff: Cutoff,
    edits: Edits,
    *,
    h: Length | None = None,
    sink: str | Path | None = None,
    **kwargs: Unpack[Prediction],
) -> Frame:
    """Fit at a historical cutoff and attach actuals to an edited forecast.

    Parameters
    ----------
    fc
        Forecast procedure.
    panel
        Panel containing the original observations.
    cutoff
        Last timestamp available for training.
    edits
        Alternative future values or expressions by column.
    h
        Length of the comparison period after the cutoff.
    sink
        Directory for Parquet batches. Supplying a directory returns a lazy scan.
    kwargs
        Additional prediction options such as quantiles, models and where.

    Returns
    -------
    DataFrame or LazyFrame
        An edited forecast with actuals and delta equal to pred minus actual.
        Supplying sink returns a scan of the written files.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> zk.scenarios.counterfactual(fc, d.panel, d.train.cutoff, {}).height
    12
    """
    if h is None:
        p = panel.replace(cutoff=cutoff)
        h = (
            p.indexed()
            .filter(pl.col(p.target).is_not_null())
            .select(pl.col("__step").max())
            .collect()
            .item()
        )
    fit = fc.fit(panel.as_of(cutoff), h=h)
    result = with_actual(predict(fit, {"counterfactual": edits}, **kwargs), panel)
    return finish(result.with_columns(delta=pl.col("pred") - pl.col("actual")), panel, sink)
