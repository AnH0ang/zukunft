"""Forecast columns, series filters and ordered frame output."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar, cast, overload
from uuid import uuid4

import polars as pl
from attrs import cmp_using

from .batches import series_batches

if TYPE_CHECKING:
    from ..panel import Panel

Frame = pl.DataFrame | pl.LazyFrame
F = TypeVar("F", bound=Frame)
Names = str | Sequence[str] | None

# Polars overloads == to build a new expression, including in generated equality methods.
expr_eq = cmp_using(eq=lambda a, b: a is b or a.meta.eq(b))


def name_tuple(by: Names) -> tuple[str, ...]:
    """Keep a single column name intact when normalizing a sequence."""
    return (by,) if isinstance(by, str) else tuple(by or ())


def collect(source: F, result: pl.LazyFrame) -> F:
    """Match the eager or lazy return type of the source frame."""
    return cast(F, result.collect() if isinstance(source, pl.DataFrame) else result)


def qname(p: float) -> str:
    """Format a quantile level as a forecast column name."""
    return f"q{p:.4f}".rstrip("0").rstrip(".")


def quantiles(q: Sequence[float] | None) -> tuple[float, ...]:
    """Validate and sort the requested probabilities at four decimal places."""
    levels = tuple(sorted(round(float(x), 4) for x in (() if q is None else q)))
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


@overload
def finish(frame: pl.DataFrame, panel: Panel, sink: None = None) -> pl.DataFrame: ...
@overload
def finish(frame: pl.DataFrame, panel: Panel, sink: str | Path | None = None) -> Frame: ...
def finish(frame: pl.DataFrame, panel: Panel, sink: str | Path | None = None) -> Frame:
    """Sort forecast rows and optionally write them as Parquet batches."""
    order = [*panel.keys, "model", "cutoff", panel.time, "fold", "sample", "scenario"]
    result = frame.sort([k for k in order if k in frame])
    if sink is None:
        return result
    return sink_batches([result], panel, sink)


def sink_batches(frames: Iterable[pl.DataFrame], panel: Panel, sink: str | Path) -> pl.LazyFrame:
    """Flush each batch before requesting the next, preserving older scans."""
    directory = Path(sink)
    directory.mkdir(exist_ok=True, parents=True)
    files: list[Path] = []
    prefix = uuid4().hex
    try:
        for frame in frames:
            for batch in series_batches(frame, panel):
                file = directory / f"{prefix}-{len(files):06d}.parquet"
                files.append(file)
                batch.write_parquet(file)
        if not files:
            raise ValueError("backtest requires at least one fold")
        return pl.scan_parquet(files)
    except BaseException:
        for path in files:
            path.unlink(missing_ok=True)
        raise


def subset(panel: Panel, where: pl.Expr | None) -> Panel:
    """Filter complete series by key or static columns."""
    if where is None:
        return panel
    if not set(where.meta.root_names()) <= set((*panel.keys, *panel.static)):
        raise ValueError("where must reference only keys and static columns")
    keys = panel.frame.filter(where).select(*panel.keys).unique()
    return panel.replace(frame=panel.frame.join(keys, on=panel.keys, how="semi", nulls_equal=True))
