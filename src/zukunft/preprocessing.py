"""Ordered operations restricted to the available training history."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from ._utils import Spec
from .outliers import Detector, _detect
from .panel import Names, Panel, _names

__all__ = ["fill_gaps", "impute", "censor", "mask", "with_columns", "outliers"]


@dataclass(frozen=True)
class Stage(Spec):
    """A preprocessing specification."""

    kind: str
    name: str
    on: Names | None = None
    method: str = ""
    expressions: tuple[pl.Expr, ...] = ()
    when: pl.Expr | None = None
    start: Any = None
    end: Any = None
    detector: Detector | None = None
    value: float | None = None


def fill_gaps(*, name: str = "fill_gaps") -> Stage:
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
    return Stage("fill_gaps", name)


def impute(
    method: str = "linear",
    *,
    on: Names | None = None,
    value: float | None = None,
    name: str = "impute",
) -> Stage:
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
    if method not in {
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
            f"Unknown impute method {method!r}. Choose linear, forward, backward, mean, median, zero or constant."
        )
    if method == "constant" and value is None:
        raise ValueError("impute('constant') requires value=.")
    return Stage("impute", name, on=on, method=method, value=value)


def censor(*, when: pl.Expr, name: str = "censor") -> Stage:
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
    return Stage("censor", name, when=when)


def mask(start: Any, end: Any, *, name: str = "mask") -> Stage:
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
    if end < start:
        raise ValueError("mask requires start <= end.")
    return Stage("mask", name, start=start, end=end)


def with_columns(*exprs: pl.Expr, name: str = "with_columns") -> Stage:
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
    return Stage("with_columns", name, expressions=exprs)


def outliers(detector: Detector, method: str = "clip", *, name: str = "outliers") -> Stage:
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
    if method not in {"clip", "null", "replace", "mask"}:
        raise ValueError("outliers method must be clip, replace, null or mask.")
    return Stage("outliers", name, method=method, detector=detector)


def _condition(stage: Stage, panel: Panel) -> pl.Expr:
    if stage.kind == "censor":
        assert stage.when is not None
        return stage.when.fill_null(False)
    return (
        pl.col(panel.time)
        .is_between(pl.lit(stage.start).cast(panel._dtype), pl.lit(stage.end).cast(panel._dtype))
        .fill_null(False)
    )


def flags(stages: Sequence[Stage], panel: Panel) -> pl.LazyFrame:
    conditions = [_condition(s, panel) for s in stages if s.kind in {"mask", "censor"}]
    return panel.frame.select(
        *panel.keys, panel.time, pl.any_horizontal(conditions or [pl.lit(False)]).alias("_zk_flag")
    )


def _fill(col: str, stage: Stage) -> pl.Expr:
    x = pl.col(col)
    method = stage.method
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
    return x.fill_null(stage.value if method == "constant" else 0)


def preprocess(stages: Sequence[Stage], panel: Panel) -> Panel:
    """Compile preprocessing operations while leaving the future untouched."""
    if not stages:
        return panel
    if any(s.kind == "fill_gaps" for s in stages):
        panel = panel._add_rows(panel._history_grid())
    indexed = panel._with_cutoff()
    avail = pl.col(panel.time) <= pl.col("cutoff")
    hist = indexed.filter(avail).drop("cutoff")
    future = indexed.filter(~avail).drop("cutoff")
    index = [*panel.keys, panel.time]
    for stage in stages:
        if stage.kind == "fill_gaps":
            continue
        if stage.kind in {"mask", "censor"}:
            prior = pl.col("_zk_flag") if "_zk_flag" in hist.collect_schema() else pl.lit(False)
            hist = hist.with_columns((prior | _condition(stage, panel)).alias("_zk_flag"))
        elif stage.kind == "outliers":
            assert stage.detector is not None
            bounds = _detect(panel.replace(frame=hist), stage.detector)
            target = pl.col(panel.target)
            replacement = {
                "clip": target.clip(pl.col("lower"), pl.col("upper")),
                "null": None,
                "mask": None,
                "replace": pl.col("pred"),
            }[stage.method]
            hist = (
                hist.join(bounds.drop("actual", "score"), on=index, how="left", nulls_equal=True)
                .with_columns(
                    pl.when(pl.col("is_outlier"))
                    .then(replacement)
                    .otherwise(target)
                    .alias(panel.target)
                )
                .drop("pred", "lower", "upper", "is_outlier")
            )
        else:
            exprs = stage.expressions
            if stage.kind == "impute":
                cols = (
                    _names(hist.collect_schema(), stage.on)
                    if stage.on is not None
                    else (panel.target,)
                )
                exprs = tuple(_fill(name, stage) for name in cols)
            hist = hist.with_columns(expr.over(panel.keys, order_by=panel.time) for expr in exprs)
    return panel.replace(frame=pl.concat([hist, future], how="diagonal_relaxed").sort(index))
