"""Column names, quantile levels and eager or lazy Polars frames."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import cast

import polars as pl
from attrs import cmp_using

Frame = pl.DataFrame | pl.LazyFrame
Names = str | Sequence[str] | None

# Polars overloads == to build a new expression, including in generated equality methods.
expr_eq = cmp_using(eq=lambda a, b: a is b or a.meta.eq(b))


def name_tuple(by: Names) -> tuple[str, ...]:
    """Keep a single column name intact when normalizing a sequence."""
    return (by,) if isinstance(by, str) else tuple(by or ())


def collect[F: Frame](source: F, result: pl.LazyFrame) -> F:
    """Match the eager or lazy return type of the source frame."""
    return cast(F, result.collect() if isinstance(source, pl.DataFrame) else result)


def qname(p: float) -> str:
    """Format a quantile level as a forecast column name."""
    return f"q{p:.4f}".rstrip("0").rstrip(".")


def quantiles(q: Sequence[float] | None) -> tuple[float, ...]:
    """Validate and sort the requested probabilities at four decimal places."""
    if q is None:
        return ()
    levels = tuple(sorted(round(float(x), 4) for x in q))
    if any(not 0 < x < 1 for x in levels) or len(set(levels)) != len(levels):
        raise ValueError("quantiles must be distinct and between 0 and 1 at four decimals")
    return levels


def qcols(frame: Frame) -> list[str]:
    """List forecast quantile columns in probability order."""
    return sorted(
        (s for s in frame.collect_schema().names() if re.fullmatch(r"q0\.\d+", s)),
        key=lambda s: float(s[1:]),
    )


def identity(frame: Frame) -> list[str]:
    """Return the columns identifying a forecast independently of its values."""
    ignore = {"actual", "pred", *qcols(frame)}
    return [c for c in frame.collect_schema().names() if c not in ignore]
