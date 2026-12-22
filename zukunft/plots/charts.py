"""Load Altair on demand and build shared chart layers."""

from __future__ import annotations

import json
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Literal, overload

import polars as pl

from ..base.frames import qcols
from .data import require

if TYPE_CHECKING:
    from altair import Chart, TopLevelMixin


def altair() -> ModuleType:
    """Load the optional Altair dependency when a chart is requested."""
    try:
        return import_module("altair")
    except ImportError as e:
        raise ImportError("Install zukunft[plots] for Altair charts") from e


def chart(df: pl.DataFrame, title: str) -> Chart:
    """Embed the frame as Vega-Lite data in a chart with the default dimensions."""
    alt = altair()
    return alt.Chart(alt.Data(values=json.loads(df.write_json())), title=title).properties(
        width=520, height=270
    )


@overload
def line(
    df: pl.DataFrame,
    title: str,
    y: str,
    *,
    x: str = "_time",
    bands: Literal[False] = False,
    points: bool = False,
    opacity: float = 1,
) -> Chart: ...
@overload
def line(
    df: pl.DataFrame,
    title: str,
    y: str,
    *,
    x: str = "_time",
    bands: bool,
    points: bool = False,
    opacity: float = 1,
) -> TopLevelMixin: ...
def line(
    df: pl.DataFrame,
    title: str,
    y: str,
    *,
    x: str = "_time",
    bands: bool = False,
    points: bool = False,
    opacity: float = 1,
) -> TopLevelMixin:
    """Draw one line per series and optionally layer forecast bands and observations."""
    alt = altair()
    require(df, x, y)
    kind = "temporal" if df.schema[x].is_temporal() else "quantitative"
    xlabel = {"_time": "Time", "period": "Step in season", "factor": "Factor"}.get(
        x, x.capitalize()
    )
    ylabel = {"pred": "Forecast", "actual": "Value", "acf": "Autocorrelation"}.get(
        y, y.capitalize()
    )
    qs = qcols(df) if bands else []
    if len(qs) >= 2:
        df = df.with_columns(_lower=pl.col(qs[0]), _upper=pl.col(qs[-1]))
    base = chart(df, title).encode(
        x=alt.X(field=x, type=kind, title=xlabel, scale=alt.Scale(zero=False)),
        color=alt.Color("_name:N", title=None, scale=alt.Scale(scheme="tableau10")),
        detail="_line:N",
        tooltip=[
            alt.Tooltip("_name:N", title="Series"),
            alt.Tooltip(field=x, type=kind, title=xlabel),
            alt.Tooltip(field=y, type="quantitative", title=ylabel, format=".4~g"),
        ],
    )
    curve = base.mark_line(point=points, opacity=opacity).encode(
        y=alt.Y(field=y, type="quantitative", title=ylabel, scale=alt.Scale(zero=False))
    )
    if len(qs) >= 2:
        region = base.mark_area(opacity=0.16).encode(
            y=alt.Y("_lower:Q", title=ylabel), y2="_upper:Q"
        )
        curve = region + curve
    if bands and "actual" in df:
        observed = (
            chart(df, title)
            .mark_line(color="#333c4d", strokeDash=[4, 3])
            .encode(x=alt.X(field=x, type=kind), y="actual:Q", detail="_series:N")
        )
        curve = observed + curve
    return curve.interactive()


def bars(
    df: pl.DataFrame, title: str, score: str, label: str = "_name", descending: bool = True
) -> Chart:
    """Rank the labeled scores in a horizontal bar chart."""
    alt = altair()
    return (
        chart(df, title)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X(field=score, type="quantitative", title=score.capitalize()),
            y=alt.Y(field=label, type="nominal", sort="-x" if descending else "x", title=None),
            color=alt.Color("_name:N", title=None, legend=None),
            tooltip=[
                alt.Tooltip(field=label, type="nominal"),
                alt.Tooltip(field=score, type="quantitative"),
            ],
        )
    )
