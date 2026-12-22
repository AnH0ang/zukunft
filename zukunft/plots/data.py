"""Select plot rows and label the series, groups and individual lines."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal, TypedDict

import polars as pl

from zukunft import metrics
from zukunft.evaluation import evaluate
from zukunft.frames import Frame, Names, name_tuple
from zukunft.panel import Panel

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted
    from zukunft.tuning import Routes

type ForecastData = Frame | Fitted | Routes


class Selection(TypedDict, total=False):
    """Filter series and identify the observation columns in a frame."""

    where: pl.Expr | None
    n: int | None
    worst: metrics.Metric | bool | int
    time: str | None
    target: str | None
    keys: Names


class PlotOptions(Selection, total=False):
    """Group selected observations by the specified columns."""

    by: Names


class PathOptions(PlotOptions, total=False):
    """Choose how many paths to draw from a fitted model."""

    samples: int


def require(df: pl.DataFrame, *columns: str) -> None:
    """Check that the frame contains all columns needed by a chart."""
    missing = [name for name in columns if name not in df]
    if missing:
        raise ValueError(f"Plot needs columns {missing}, check the input frame")


def plot_data(
    data: Panel | ForecastData,
    *,
    where: pl.Expr | None = None,
    n: int | None = None,
    worst: metrics.Metric | bool | int = False,
    by: Names = None,
    time: str | None = None,
    target: str | None = None,
    keys: Names = None,
    source: Literal[
        "predict", "sample", "insample", "residuals", "importance", "components"
    ] = "predict",
    samples: int = 50,
) -> pl.DataFrame:
    """Select series and label groups and individual lines for plotting."""
    panel: Panel | None = data if isinstance(data, Panel) else getattr(data, "panel", None)
    if panel is not None:
        keys = list(panel.keys)
        time = panel.time
    if isinstance(data, Panel):
        target = data.target
        data = data.frame
    elif panel is not None:
        get_frame = getattr(data, source)
        data = get_frame(samples) if source == "sample" else get_frame()
    if not isinstance(data, Frame):
        raise TypeError("Pass a Panel, a Fitted object or a Polars frame")
    if where is not None:
        data = data.filter(where)
    df = data.collect() if isinstance(data, pl.LazyFrame) else data
    if target is not None and target in df and target != "actual":
        df = df.rename({target: "actual"})
    if time is None and source != "importance":
        barrier = next((x for x in ("model", "actual", "pred") if x in df), None)
        if barrier and df.columns.index(barrier) > 0:
            time = df.columns[df.columns.index(barrier) - 1]
    if keys is None and time is not None and time in df:
        keys = df.columns[: df.columns.index(time)]
    group = [c for c in name_tuple(keys) if c in df]
    if where is not None and df.is_empty():
        raise ValueError("No rows selected, change where")
    if group and (n is not None or worst):
        if worst:
            metric = worst if isinstance(worst, metrics.Metric) else metrics.mae()
            require(df, "pred", "actual")
            scores = evaluate(df, [metric], by=group, panel=panel)
            selected = scores.sort(metric.name, descending=metric.lower_is_better, nulls_last=True)
            if type(worst) is int:
                n = worst
        else:
            selected = df.select(group).unique().sort(group)
        if n is not None:
            if n < 1:
                raise ValueError("n must be positive")
            df = df.join(selected.head(n), on=group, how="semi", nulls_equal=True)
    if by is None:
        split = group + [s for s in ("model", "scenario") if s in df and s not in group]
    else:
        split = name_tuple(by)
        require(df, *split)

    def label(cols: Sequence[str]) -> pl.Expr:
        if not cols:
            return pl.lit("Series")
        parts = [pl.col(c).cast(pl.String).fill_null("∅") for c in cols]
        return pl.concat_str(parts, separator=" · ")

    detail = [s for s in ("model", "scenario", "sample", "fold") if s in df]
    # In-sample residuals have a new cutoff at each time step.
    if "cutoff" in df and (source != "residuals" or ("step" in df and df["step"].n_unique() > 1)):
        detail.append("cutoff")
    line = list(dict.fromkeys([*group, *split, *detail]))
    df = df.with_columns(_name=label(split), _line=label(line), _series=label(group))
    if time is not None and time in df:
        df = df.with_columns(pl.col(time).alias("_time"))
    return df
