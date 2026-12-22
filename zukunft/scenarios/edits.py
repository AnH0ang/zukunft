"""Edit future covariates and check them against the training range."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import polars as pl

from zukunft.forecaster import Fitted
from zukunft.models.capabilities import inputs as model_inputs
from zukunft.models.combined import BaseNamedModel
from zukunft.panel import Panel

type Edits = Mapping[str, pl.Expr | float | int | str]
type Scenarios = Mapping[str, Edits]


def _consumed_columns(fitted: Fitted, panel: Panel) -> dict[str, set[str]]:
    # Forecaster lists members before their combinations, including nested ensembles.
    inputs: dict[str, set[str]] = {}
    for name, model in fitted.spec.models.items():
        if isinstance(model, BaseNamedModel):
            inputs[name] = {col for member in model.members for col in inputs[member]}
        else:
            inputs[name] = set(model_inputs(model, panel))
    return inputs


def edit_panel(f: Fitted, edits: Edits, h: int, models: Sequence[str] | None) -> Panel:
    """Apply edits in time order to future rows of each series."""
    panel = f.panel.as_of(None).extend(h)
    inputs = _consumed_columns(f, panel)
    editable = {*panel.known, *panel.static}
    expressions = []
    for col, value in edits.items():
        if col not in editable:
            raise ValueError(f"scenario edits require a known or static column, got {col}")
        for model in models or inputs:
            if model not in inputs or col not in inputs[model]:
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


def _outside_share(column: str, dtype: pl.DataType, h: int) -> pl.Expr:
    step = pl.col("__step")
    train = pl.col(column).filter(step <= 0).drop_nulls()
    future = pl.col(column).filter(step.is_between(1, h))
    if dtype.is_numeric():
        inside = future.is_between(train.min(), train.max())
    else:
        inside = future.is_in(train.implode())
    return (~inside).mean().alias(column)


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
        if not edits:
            continue
        frame = edit_panel(fitted, edits, fitted.h, models).indexed()
        schema = frame.collect_schema()
        shares = frame.select(_outside_share(col, schema[col], fitted.h) for col in edits)
        rows.extend(
            (label, col, share) for col, share in shares.collect().row(0, named=True).items()
        )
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
