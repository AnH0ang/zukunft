"""Named scores and their integration with a shared evaluation frame."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Literal

import polars as pl
from attrs import Attribute, evolve, field, fields, frozen
from cattrs import unstructure

from zukunft.frames import expr_eq

from .inputs import MetricInputs


@frozen
class Metric:
    """A named aggregate expression and its optimization direction.

    Parameters
    ----------
    name
        Output column name.
    expr
        A Polars aggregation over forecast rows.
    lower_is_better
        Minimize the score when true, maximize it otherwise.
    season
        Historical lag used to compute a scale for relative errors.
    vs
        Optional model name to align as a benchmark.
    infer_quantiles
        Read the quantile levels from the forecast schema.

    Returns
    -------
    Metric
        A named score suitable for evaluation, routing and tuning.

    Examples
    --------
    >>> score = Metric("maximum", (pl.col("actual") - pl.col("pred")).abs().max())
    >>> score.direction
    'minimize'
    """

    name: str
    expr: pl.Expr = field(eq=expr_eq, hash=False)
    lower_is_better: bool = True
    season: int | str | None = None
    vs: str | None = None
    infer_quantiles: bool = False

    @property
    def direction(self) -> Literal["minimize", "maximize"]:
        """Direction used by Optuna and model selection.

        Returns
        -------
        str
            Either minimize or maximize.

        Examples
        --------
        >>> from zukunft.metrics import coverage
        >>> coverage(0.1, 0.9).direction
        'maximize'
        """
        return "minimize" if self.lower_is_better else "maximize"

    def replace(self, **changes: object) -> Metric:
        """Return a variant, using a custom metric when replacing the formula."""
        if "expr" in changes:
            values = unstructure(self, unstructure_as=Metric)
            return Metric(**(values | changes))
        return evolve(self, **changes)

    def bind(self, inputs: MetricInputs) -> tuple[MetricInputs, pl.Expr]:
        """Return the evaluation inputs and the expression to aggregate.

        A custom metric can refer to a column named ``scale`` or ``_benchmark``.
        Prepare those columns on a separate frame so metrics with different
        lags or reference models can use the same column names.
        """
        if self.season is None and self.vs is None and not self.infer_quantiles:
            return inputs, self.expr
        inputs = inputs.fork()
        columns = []
        if self.season is not None:
            columns.append(inputs.scale(self.name, self.season, pl.Expr.abs).alias("scale"))
        if self.vs is not None:
            columns.append(inputs.benchmark(self.vs).alias("_benchmark"))
        if self.infer_quantiles:
            levels = inputs.levels(self.name)
            if "_zk_pinball" in self.expr.meta.root_names():
                from .probabilistic import pinball_loss

                columns.append(pinball_loss(levels).alias("_zk_pinball"))
        inputs.frame = inputs.frame.with_columns(columns)
        return inputs, self.expr


def custom(expr: pl.Expr, lower_is_better: bool = True) -> Metric:
    """Name a score with a Polars alias and set its direction.

    Parameters
    ----------
    expr
        A Polars aggregation with a unique alias for the output column.
    lower_is_better
        Whether lower values rank ahead of higher ones.

    Returns
    -------
    Metric
        A score named after the expression's alias.

    Examples
    --------
    >>> custom(pl.col("pred").max().alias("peak")).name
    'peak'
    """
    return Metric(expr.meta.output_name(), expr, lower_is_better)


def metric_fields[T](_: type, attributes: list[Attribute[T]]) -> list[Attribute[T]]:
    """Keep Metric's positional arguments when subclasses override defaults.

    Compute the expression after all inputs, including inferred quantiles.
    """
    by_name = {a.name: a for a in attributes}
    inputs = [by_name.pop(f.name) for f in fields(Metric) if by_name[f.name].init]
    expr = by_name.pop("expr")
    return [*inputs, *by_name.values(), expr]


@frozen
class BaseDerivedMetric(Metric, ABC):
    """Use one formula for both a standalone expression and a full evaluation."""

    expr: pl.Expr = field(init=False, eq=False)

    @expr.default
    def _expression(self) -> pl.Expr:
        """Build a standalone score expression with the requested output name."""
        return self.score(None).alias(self.name)

    def bind(self, inputs: MetricInputs) -> tuple[MetricInputs, pl.Expr]:
        """Resolve the score against the shared evaluation frame."""
        return inputs, self.score(inputs)

    @abstractmethod
    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Use literal input names for .expr and resolved columns for evaluate."""
