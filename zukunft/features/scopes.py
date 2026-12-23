"""Time windows, full histories and cross-series reductions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import ClassVar, Self

import polars as pl
from attrs import evolve, field, frozen

from zukunft.frames import name_tuple
from zukunft.panel import Length, Panel, steps


def as_expressions(expr: pl.Expr | Sequence[pl.Expr]) -> tuple[pl.Expr, ...]:
    """Normalize a single reduction or a sequence of reductions to a tuple."""
    return (expr,) if isinstance(expr, pl.Expr) else tuple(expr)


@frozen
class Scope(ABC):
    """Reduction and the rows it can read."""

    expressions: tuple[pl.Expr, ...] = field(converter=as_expressions)
    fdr: float | None = None
    kind: ClassVar[str]
    full_history: ClassVar[bool] = False
    cross_series: ClassVar[bool] = False

    def replace(self, **changes: object) -> Self:
        """Return a feature scope with the selected settings changed."""
        return evolve(self, **changes)

    @abstractmethod
    def reduce(self, frame: pl.LazyFrame, panel: Panel) -> pl.LazyFrame:
        """Add the scoped features to the visible columns in one operation."""


@frozen
class Window(Scope):
    """Reduce over a trailing or expanding window ending at each row."""

    kind = "window"
    n: Length | None = None

    def __attrs_post_init__(self) -> None:
        """Check that an explicit row count is positive."""
        if isinstance(self.n, int) and self.n < 1:
            raise ValueError("window length must be positive or None.")

    def bind(self, expr: pl.Expr, panel: Panel, *, ordered: bool = False) -> pl.Expr:
        """Roll over row positions within each time-ordered series."""
        n = steps(self.n, panel.freq) if self.n is not None else 2**32
        # Build the index inside each group. Polars maps each reduction back
        # to its input row without a second copy of the plan or a join.
        index = pl.int_range(pl.len())
        rolling = expr.rolling(index, period=f"{n}i")
        if ordered:
            # One result per input position, with each series contiguous.
            return rolling.over(panel.keys, mapping_strategy="explode")
        return rolling.over(panel.keys, order_by=panel.time)

    def reduce(self, frame: pl.LazyFrame, panel: Panel, *, ordered: bool = False) -> pl.LazyFrame:
        """Evaluate the reductions together on the input rows."""
        return frame.with_columns(self.bind(e, panel, ordered=ordered) for e in self.expressions)


def window(expr: pl.Expr | Sequence[pl.Expr], n: Length | None = None) -> Window:
    """Reduce over trailing rows within a series.

    Parameters
    ----------
    expr
        One or more aggregation expressions.
    n
        Window length. Leave unset for an expanding window.

    Returns
    -------
    Scope
        A feature with row-specific trailing history.
    """
    return Window(expr, n=n)


@frozen
class History(Scope):
    """Reduce each series over its visible training history."""

    kind = "history"
    full_history = True

    def reduce(self, frame: pl.LazyFrame, panel: Panel, *, ordered: bool = False) -> pl.LazyFrame:
        """Join the reductions through each cutoff to every row of that series."""
        keys = panel.keys
        if panel._has_fixed_cutoff:
            hist = frame.filter(pl.col(panel.time) <= pl.lit(panel.cutoff).cast(panel.dtype))
        else:
            hist = (
                frame.join(
                    panel.cutoffs(), on=keys, how="left", nulls_equal=True, maintain_order="left"
                )
                .filter(pl.col(panel.time) <= pl.col("cutoff"))
                .drop("cutoff")
            )
        if not ordered:
            hist = hist.sort(*keys, panel.time)
        agg = hist.group_by(keys).agg(self.expressions)
        return frame.join(agg, on=keys, how="left", nulls_equal=True, maintain_order="left")


def history(expr: pl.Expr | Sequence[pl.Expr]) -> History:
    """Summarize training history once per series.

    Parameters
    ----------
    expr
        Aggregation expression or expressions.

    Returns
    -------
    Scope
        Features computed up to the training cutoff.
    """
    return History(expr)


@frozen
class Across(Scope):
    """Reduce across series at the same timestamp."""

    kind = "across"
    cross_series = True
    by: tuple[str, ...] = field(default=(), converter=name_tuple)

    def bind(self, expr: pl.Expr, panel: Panel) -> pl.Expr:
        """Broadcast a reduction over the timestamp and optional grouping columns."""
        if not set(self.by) <= set((*panel.keys, *panel.static, *panel.known)):
            raise ValueError("across by= must be series keys, static or known columns.")
        return expr.over(panel.time, *self.by)

    def reduce(self, frame: pl.LazyFrame, panel: Panel) -> pl.LazyFrame:
        """Evaluate the reductions together on the input rows."""
        return frame.with_columns(self.bind(e, panel) for e in self.expressions)


def across(expr: pl.Expr | Sequence[pl.Expr], by: str | Sequence[str] | None = None) -> Across:
    """Reduce over series observed at a common time.

    Parameters
    ----------
    expr
        One or more aggregation expressions.
    by
        Optional grouping columns for independent reductions at each time.

    Returns
    -------
    Scope
        A cross-series feature.
    """
    return Across(expr, by=by)


# Sequence accepts lists of any one feature type, such as the output of lags.
# Restrict recursive groups to lists and tuples so strings cannot nest as features.
type Feature = pl.Expr | Scope | Sequence[pl.Expr | Scope] | list[Feature] | tuple[Feature, ...]


def iter_features(items: Sequence[Feature]) -> Iterator[tuple[pl.Expr, Scope | None]]:
    """Yield expressions and their scopes in declaration order, flattening nested lists."""
    for item in items:
        if isinstance(item, pl.Expr):
            yield item, None
        elif isinstance(item, Scope):
            for expr in item.expressions:
                yield expr, item
        elif isinstance(item, (list, tuple)):
            yield from iter_features(item)
        else:
            raise TypeError("features must contain Polars expressions, lists or scoped reductions.")


def feature_names(features: Sequence[Feature]) -> list[str]:
    """Return the output column names in feature order."""
    return [expr.meta.output_name() for expr, _ in iter_features(features)]


def has_across(features: Sequence[Feature]) -> bool:
    """Return whether any reduction needs values from other series."""
    return any(s is not None and s.cross_series for _, s in iter_features(features))
