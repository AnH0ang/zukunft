"""Ordered operations restricted to the available training history."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Self

import polars as pl

from .outliers import Detector
from .panel import Names, Panel, resolve_names

__all__ = ["fill_gaps", "impute", "censor", "mask", "with_columns", "outliers"]


@dataclass(frozen=True)
class Stage:
    """An operation on the training history."""

    name: str
    kind: ClassVar[str]
    excludes_labels: ClassVar[bool] = False

    def replace(self, **changes: Any) -> Self:
        """Return a preprocessing stage with the selected settings changed."""
        return replace(self, **changes)

    def prepare(self, panel: Panel) -> Panel:
        """Restore the grid before splitting off future rows if required."""
        return panel

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        """Apply the operation to the available training rows."""
        return history


@dataclass(frozen=True)
class FillGaps(Stage):
    kind = "fill_gaps"

    def prepare(self, panel: Panel) -> Panel:
        return panel._add_rows(panel.history_grid())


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


@dataclass(frozen=True)
class Impute(Stage):
    kind = "impute"
    method: str
    on: Names | None
    value: float | None

    def __post_init__(self) -> None:
        if self.method not in {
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
        }:
            raise ValueError(
                f"Unknown impute method {self.method!r}. Choose linear, forward, backward, mean, median, zero or constant."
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
        linear, nearest, forward, backward, zero, constant, mean or median.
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


class BaseExclusion(Stage, ABC):
    excludes_labels = True

    @abstractmethod
    def condition(self, panel: Panel) -> pl.Expr:
        """Identify rows excluded from training and scoring."""

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        prior = pl.col("_zk_flag") if "_zk_flag" in history.collect_schema() else pl.lit(False)
        return history.with_columns((prior | self.condition(panel)).alias("_zk_flag"))


@dataclass(frozen=True)
class Censor(BaseExclusion):
    kind = "censor"
    when: pl.Expr

    def condition(self, panel: Panel) -> pl.Expr:
        return self.when.fill_null(False)


def censor(*, when: pl.Expr, name: str = "censor") -> Censor:
    """Exclude matched rows as labels while retaining the records.

    Parameters
    ----------
    when
        Boolean expression identifying censored rows.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A censoring stage.

    Examples
    --------
    >>> stage = censor(when=pl.col("stock") == 0)
    """
    return Censor(name, when)


@dataclass(frozen=True)
class Mask(BaseExclusion):
    kind = "mask"
    start: Any
    end: Any

    def __post_init__(self) -> None:
        if self.end < self.start:
            raise ValueError("mask requires start <= end.")

    def condition(self, panel: Panel) -> pl.Expr:
        return (
            pl.col(panel.time)
            .is_between(pl.lit(self.start).cast(panel.dtype), pl.lit(self.end).cast(panel.dtype))
            .fill_null(False)
        )


def mask(start: Any, end: Any, *, name: str = "mask") -> Mask:
    """Exclude an inclusive time span from training labels and scoring.

    Parameters
    ----------
    start
        First excluded timestamp, inclusive.
    end
        Last excluded timestamp, inclusive.
    name
        Unique stage name.

    Returns
    -------
    Stage
        A time mask.

    Examples
    --------
    >>> stage = mask(10, 12)
    """
    return Mask(name, start, end)


@dataclass(frozen=True)
class WithColumns(Stage):
    kind = "with_columns"
    expressions: tuple[pl.Expr, ...]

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


@dataclass(frozen=True)
class Outliers(Stage):
    kind = "outliers"
    detector: Detector
    method: str

    def __post_init__(self) -> None:
        if self.method not in {"clip", "null", "replace", "mask"}:
            raise ValueError("outliers method must be clip, replace, null or mask.")

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        bounds = self.detector.detect(panel.replace(frame=history))
        target = pl.col(panel.target)
        replacement = {
            "clip": target.clip(pl.col("lower"), pl.col("upper")),
            "null": None,
            "mask": None,
            "replace": pl.col("pred"),
        }[self.method]
        return (
            history.join(
                bounds.drop("actual", "score"),
                on=[*panel.keys, panel.time],
                how="left",
                nulls_equal=True,
            )
            .with_columns(
                pl.when(pl.col("is_outlier"))
                .then(replacement)
                .otherwise(target)
                .alias(panel.target)
            )
            .drop("pred", "lower", "upper", "is_outlier")
        )


def outliers(detector: Detector, method: str = "clip", *, name: str = "outliers") -> Outliers:
    """Clip, replace or null unusual target values.

    Parameters
    ----------
    detector
        Configured outlier detection rule.
    method
        Treatment for detected values. Choose 'clip', 'replace', 'null' or 'mask'.
    name
        Unique stage name.

    Returns
    -------
    Stage
        An outlier treatment stage.

    Examples
    --------
    >>> from zukunft.outliers import hampel
    >>> stage = outliers(hampel(7), method="clip")
    """
    return Outliers(name, detector, method)


def flags(stages: Sequence[Stage], panel: Panel) -> pl.LazyFrame:
    conditions = [s.condition(panel) for s in stages if isinstance(s, BaseExclusion)]
    return panel.frame.select(
        *panel.keys, panel.time, pl.any_horizontal(conditions or [pl.lit(False)]).alias("_zk_flag")
    )


def preprocess(stages: Sequence[Stage], panel: Panel) -> Panel:
    """Compile preprocessing operations while leaving the future untouched."""
    if not stages:
        return panel
    # Grid preparation is idempotent and can otherwise duplicate the input plan.
    for stage in stages:
        ready = stage.prepare(panel)
        if ready is not panel:
            panel = ready
            break
    indexed = panel.with_cutoff()
    avail = pl.col(panel.time) <= pl.col("cutoff")
    hist = indexed.filter(avail).drop("cutoff")
    future = indexed.filter(~avail).drop("cutoff")
    for stage in stages:
        hist = stage.apply(panel, hist)
    return panel.replace(
        frame=pl.concat([hist, future], how="diagonal_relaxed").sort(*panel.keys, panel.time)
    )
