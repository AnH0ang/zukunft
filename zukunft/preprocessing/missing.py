"""Restore missing rows and fill nulls within each series."""

from __future__ import annotations

import polars as pl
from attrs import frozen

from zukunft.panel import Names, Panel, resolve_names
from zukunft.panel.grid import add_rows

from .pipeline import Stage

__all__ = ["fill_gaps", "impute"]

_METHODS = (
    "linear",
    "nearest",
    "forward",
    "backward",
    "ffill",
    "bfill",
    "zero",
    "constant",
    "mean",
    "median",
)


@frozen
class FillGaps(Stage):
    kind = "fill_gaps"

    def prepare(self, panel: Panel) -> Panel:
        return add_rows(panel, panel.history_grid())


def fill_gaps(*, name: str = "fill_gaps") -> FillGaps:
    """Insert missing history rows on the panel's regular grid.

    Parameters
    ----------
    name
        Stage identifier.

    Returns
    -------
    Stage
        A grid restoration stage.

    Examples
    --------
    >>> stage = fill_gaps()
    """
    return FillGaps(name)


@frozen
class Impute(Stage):
    kind = "impute"
    method: str
    on: Names | None
    value: float | None

    def __attrs_post_init__(self) -> None:
        if self.method not in _METHODS:
            raise ValueError(
                f"Unknown impute method {self.method!r}. Choose from {', '.join(_METHODS)}."
            )
        if self.method == "constant" and self.value is None:
            raise ValueError("impute('constant') requires value=.")

    def fill_expr(self, col: str) -> pl.Expr:
        x = pl.col(col)
        method = self.method
        if method in {"linear", "nearest"}:
            return x.interpolate(method=method)
        if method in {"ffill", "forward"}:
            return x.forward_fill()
        if method in {"bfill", "backward"}:
            return x.backward_fill()
        if method == "median":
            return x.fill_null(x.median())
        if method == "mean":
            return x.fill_null(x.mean())
        return x.fill_null(self.value if method == "constant" else 0)

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        cols = (
            resolve_names(history.collect_schema(), self.on)
            if self.on is not None
            else (panel.target,)
        )
        return history.with_columns(
            self.fill_expr(c).over(panel.keys, order_by=panel.time) for c in cols
        )


def impute(
    method: str = "linear",
    *,
    on: Names | None = None,
    value: float | None = None,
    name: str = "impute",
) -> Impute:
    """Fill null values within each training series.

    Parameters
    ----------
    method
        linear, nearest, forward (ffill), backward (bfill), zero, constant, mean or median.
    on
        Column names or selector. The default is the target.
    value
        Fill value for the 'constant' method.
    name
        Unique stage name.

    Returns
    -------
    Stage
        An imputation stage.

    Examples
    --------
    >>> stage = impute("forward", on="price")
    """
    return Impute(name, method, on, value)
