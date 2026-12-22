"""Compute training columns from ordered Polars expressions."""

from __future__ import annotations

import polars as pl
from attrs import field, frozen

from zukunft.panel import Panel

from .pipeline import Stage

__all__ = ["with_columns"]


@frozen
class WithColumns(Stage):
    kind = "with_columns"
    expressions: tuple[pl.Expr, ...] = field(converter=tuple)

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        return history.with_columns(
            expr.over(panel.keys, order_by=panel.time) for expr in self.expressions
        )


def with_columns(*exprs: pl.Expr, name: str = "with_columns") -> WithColumns:
    """Evaluate Polars expressions on time-ordered training rows.

    Parameters
    ----------
    *exprs
        Polars expressions evaluated per series on ordered training rows.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A column update stage.

    Examples
    --------
    >>> stage = with_columns(pl.col("price").forward_fill())
    """
    return WithColumns(name, exprs)
