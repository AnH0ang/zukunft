"""Load Altair on demand and build shared chart layers."""

from __future__ import annotations

import json
from datetime import date
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

import polars as pl

from zukunft.frames import qcols

from .data import require

if TYPE_CHECKING:
    from altair import Axis, Chart, Color, Shape, Tooltip, TopLevelMixin, X, Y

PALETTE = [
    "#1264A3",
    "#C45116",
    "#008372",
    "#8053A5",
    "#B23F70",
    "#8B6B15",
    "#4A93B6",
    "#63564F",
    "#568440",
    "#676E99",
]
_FRACTIONS = {"mape", "smape", "wape", "coverage", "skill"}
_ACRONYMS = {"mae", "mse", "rmse", "mase", "rmsse", "crps", "mape", "smape", "wape"}


def altair() -> ModuleType:
    """Load the optional Altair dependency when a chart is requested."""
    try:
        return import_module("altair")
    except ImportError as e:
        raise ImportError("Install zukunft[plots] for Altair charts") from e


def chart(df: pl.DataFrame, title: str, *, subtitle: str | None = None) -> Chart:
    """Set local defaults so callers can layer charts and apply their own theme."""
    alt = altair()
    if df.schema.get("_time") == pl.Date:
        # Date-only ISO strings are parsed at UTC midnight, which can shift the local day.
        df = df.with_columns(pl.col("_time").dt.strftime("%Y-%m-%dT00:00:00"))
    heading = alt.TitleParams(
        text=title,
        anchor="start",
        fontSize=16,
        color="#1E293B",
        offset=12,
        subtitle=subtitle or alt.Undefined,
        subtitleFontSize=12,
        subtitleColor="#475569",
        subtitlePadding=5,
    )
    return alt.Chart(alt.Data(values=json.loads(df.write_json())), title=heading).properties(
        width=540, height=260, view=alt.ViewConfig(stroke=None)
    )


def axis(*, grid: bool = True, baseline: bool = False, **kwargs: object) -> Axis:
    """Keep grid lines light, with an optional stronger line at zero."""
    alt = altair()
    grid_color = "#E2E8F0"
    if baseline:
        grid_color = alt.condition("datum.value === 0", alt.value("#64748B"), alt.value(grid_color))
    return alt.Axis(
        domain=False,
        grid=grid,
        gridColor=grid_color,
        ticks=False,
        labelPadding=7,
        labelColor="#475569",
        labelFontSize=12,
        titleColor="#334155",
        titleFontSize=12,
        titlePadding=10,
        **kwargs,
    )


def series_color(df: pl.DataFrame) -> Color:
    """Use a consistent palette and omit redundant one-item legends."""
    alt = altair()
    names = df["_name"].unique().sort().to_list()
    legend = alt.Legend(
        orient="top",
        columns=3,
        title=None,
        labelColor="#334155",
        labelFontSize=12,
        symbolOpacity=1,
        columnPadding=16,
        labelLimit=138,
    )
    return alt.Color(
        "_name:N",
        title=None,
        scale=alt.Scale(domain=names, range=PALETTE),
        legend=legend if len(names) > 1 else None,
    )


def _series_shape(color: Color) -> Shape:
    """Match marker shapes to colors in a single legend."""
    alt = altair()
    return alt.Shape(
        "_name:N",
        title=None,
        legend=color["legend"],
        scale=alt.Scale(
            domain=color["scale"].domain,
            range=["circle", "square", "triangle-up", "diamond", "cross", "triangle-down"],
        ),
    )


def _label(field: str) -> str:
    if field in _ACRONYMS:
        return field.upper()
    return {
        "pred": "Forecast",
        "actual": "Value",
        "residual": "Actual − forecast",
        "period": "Step in season",
        "step": "Forecast step",
        "factor": "Multiplier",
        "importance": "Mean importance",
        "gaps": "Missing steps",
    }.get(field, field.replace("_", " ").capitalize() if field.islower() else field)


def _number(field: str, title: str) -> Tooltip:
    return altair().Tooltip(
        field=field,
        type="quantitative",
        title=title,
        format=".4~p" if field in _FRACTIONS else ",.4~g",
    )


def time_tooltip(df: pl.DataFrame) -> Tooltip:
    """Include the full date and, for timestamps, time of day on hover."""
    alt = altair()
    dtype = df.schema["_time"]
    if dtype.is_temporal():
        fmt = "%d %b %Y" if dtype == pl.Date else "%d %b %Y %H:%M:%S"
        return alt.Tooltip("_time:T", title="Time", format=fmt)
    return alt.Tooltip("_time:Q", title="Time")


def _horizontal(df: pl.DataFrame, field: str) -> X:
    alt = altair()
    dtype = df.schema[field]
    temporal = dtype.is_temporal()
    title = "Time" if field == "_time" else _label(field)
    if temporal:
        # Vega measures time in milliseconds.
        step = 86_400_000 if dtype == pl.Date else alt.Undefined
        ticks = axis(grid=False, tickMinStep=step, labelOverlap="greedy")
        if dtype == pl.Date:
            start, end = df[field].min(), df[field].max()
            if start == end:
                ticks.format = "%d %b %Y"
            elif isinstance(start, date) and isinstance(end, date) and start.year == end.year:
                title = (
                    start.strftime("%B %Y") if start.month == end.month else f"Date ({start.year})"
                )
    else:
        step = 1 if dtype.is_integer() else alt.Undefined
        ticks = axis(grid=False, tickMinStep=step, tickCount=8, labelOverlap="greedy")
        if dtype.is_integer() and df[field].n_unique() <= 8:
            ticks.values = df[field].drop_nulls().unique().sort().to_list()
            ticks.format = "d"
    return alt.X(
        field=field,
        type="temporal" if temporal else "quantitative",
        title=title,
        axis=ticks,
        scale=alt.Scale(zero=alt.Undefined if temporal else False, padding=8, nice=False),
    )


def trajectory(
    base: Chart, color: Color, *, single: bool, points: bool, opacity: float = 1
) -> Chart:
    """Use visible markers for isolated points and connect successive observations."""
    alt = altair()
    if points or single:
        base = base.encode(shape=_series_shape(color))
    if single:
        return base.mark_point(
            filled=True, size=80, opacity=opacity, stroke="white", strokeWidth=1, clip=True
        )
    marker = alt.OverlayMarkDef(
        size=54, stroke="white", strokeWidth=1, filled=True, opacity=opacity
    )
    return base.mark_line(
        point=marker if points else False,
        strokeWidth=2.2,
        strokeJoin="round",
        opacity=opacity,
        clip=True,
    )


def line(
    df: pl.DataFrame,
    title: str,
    y: str,
    *,
    x: str = "_time",
    points: bool = False,
    opacity: float = 1,
    bind_y: bool = True,
    subtitle: str | None = None,
) -> Chart:
    """Plot each series separately, even when several share a color."""
    alt = altair()
    require(df, x, y)
    ylabel = "Total forecast" if x == "factor" else _label(y)
    tooltip = [
        alt.Tooltip("_name:N", title="Series"),
        time_tooltip(df) if x == "_time" else _number(x, _label(x)),
        _number(y, ylabel),
    ]
    if x == "period":
        tooltip.append(time_tooltip(df))
    if "sample" in df:
        tooltip.append(alt.Tooltip("sample:N", title="Sample"))
    color = series_color(df)
    base = chart(df, title, subtitle=subtitle).encode(
        x=_horizontal(df, x),
        y=alt.Y(
            field=y,
            type="quantitative",
            title=ylabel,
            scale=alt.Scale(zero=y == "residual", padding=8),
            axis=axis(
                baseline=y == "residual",
                tickCount=6,
                format=".4~p" if y in _FRACTIONS else alt.Undefined,
            ),
        ),
        color=color,
        detail="_line:N",
        tooltip=tooltip,
    )
    single = df["_line"].n_unique() == df.height
    return trajectory(base, color, single=single, points=points, opacity=opacity).interactive(
        bind_y=bind_y
    )


def forecast_lines(df: pl.DataFrame, title: str) -> TopLevelMixin:
    """Layer intervals, point forecasts and one observation per series and time."""
    alt = altair()
    require(df, "_time", "pred")
    single = df["_line"].n_unique() == df.height
    one_time = df["_time"].n_unique() == 1
    actuals = "actual" in df and df["actual"].null_count() < df.height
    # A line alone cannot represent an observation surrounded by missing values.
    diamonds = actuals and (one_time or df["actual"].has_nulls())
    tooltip = [
        alt.Tooltip("_name:N", title="Series"),
        time_tooltip(df),
        _number("pred", "Forecast"),
    ]
    if "fold" in df:
        tooltip.append(alt.Tooltip("fold:N", title="Fold"))
    notes = []
    if actuals:
        notes.append(
            "Diamonds show actual values" if diamonds else "Dashed line shows actual values"
        )
        tooltip.append(_number("actual", "Actual"))
    qs = qcols(df)
    if len(qs) >= 2:
        df = df.with_columns(_lower=pl.col(qs[0]), _upper=pl.col(qs[-1]))
        lo, hi = (f"{100 * float(q[1:]):g}%" for q in (qs[0], qs[-1]))
        notes.append(f"{'Bars span' if single else 'Shading spans'} the {lo} and {hi} quantiles")
        tooltip.extend([_number("_lower", f"{lo} quantile"), _number("_upper", f"{hi} quantile")])

    color = series_color(df)
    if one_time:
        # Separate simultaneous forecasts so their intervals don't cover one another.
        label = "_name" if df["_name"].n_unique() == df.height else "_line"
        horizontal = alt.X(
            field=label,
            type="nominal",
            title=f"Time {df['_time'][0]}",
            axis=axis(grid=False, labelAngle=0, labelLimit=140),
        )
        color["legend"] = None
    else:
        horizontal = _horizontal(df, "_time")
    base = chart(df, title, subtitle="  ·  ".join(notes)).encode(
        x=horizontal,
        color=color,
        detail="_line:N",
        tooltip=tooltip,
    )
    ylabel = "Value" if actuals else "Forecast"

    def vertical(field: str) -> Y:
        return alt.Y(
            field=field,
            type="quantitative",
            title=ylabel,
            scale=alt.Scale(zero=False, padding=8),
            axis=axis(tickCount=6),
            stack=None,
        )

    curve = trajectory(base, color, single=single, points=True).encode(y=vertical("pred"))
    if len(qs) >= 2:
        region = (
            base.mark_rule(strokeWidth=5, opacity=0.45, clip=True)
            if single
            else base.mark_area(opacity=0.15, clip=True)
        )
        curve = region.encode(y=vertical("_lower"), y2="_upper:Q") + curve
    if actuals:
        observed = alt.Chart(base.data).encode(
            x=horizontal,
            y=vertical("actual"),
            detail="_series:N",
            tooltip=[
                alt.Tooltip("_series:N", title="Series"),
                time_tooltip(df),
                _number("actual", "Actual"),
            ],
        )
        if one_time:
            observed = observed.mark_point(
                color="#334155", shape="diamond", size=170, strokeWidth=2, clip=True
            )
        else:
            marker = alt.OverlayMarkDef(shape="diamond", size=80, filled=True)
            observed = observed.transform_aggregate(
                groupby=["_series", "_time", "actual"]
            ).mark_line(
                color="#334155",
                strokeDash=[6, 4],
                strokeWidth=2,
                clip=True,
                point=marker if diamonds else False,
            )
        curve = curve + observed
    return curve.interactive(bind_x=not one_time)


def bars(
    df: pl.DataFrame,
    title: str,
    score: str,
    label: str = "_name",
    descending: bool = True,
    *,
    subtitle: str | None = None,
) -> Chart:
    """Rank the labeled scores using a common zero baseline and one hue."""
    alt = altair()
    xlabel = _label(score)
    if score == "gaps" and df[score].max() == 0:
        subtitle = "No missing time steps in the selected series"
    return (
        chart(df, title, subtitle=subtitle)
        .properties(height=alt.Step(30))
        .mark_bar(color=PALETTE[0], size=18, cornerRadiusEnd=2)
        .encode(
            x=alt.X(
                field=score,
                type="quantitative",
                title=xlabel,
                scale=alt.Scale(zero=True),
                axis=axis(
                    tickCount=6,
                    tickMinStep=1 if score == "gaps" else alt.Undefined,
                    format=".4~p" if score in _FRACTIONS else alt.Undefined,
                ),
            ),
            y=alt.Y(
                field=label,
                type="nominal",
                sort="-x" if descending else "x",
                title=None,
                axis=axis(grid=False, labelLimit=200),
            ),
            tooltip=[
                alt.Tooltip(
                    field=label, type="nominal", title="Feature" if label == "_label" else "Series"
                ),
                _number(score, xlabel),
            ],
        )
    )
