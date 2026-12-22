"""Identify demand patterns, missing observations and outliers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

import polars as pl

from zukunft.frames import Frame
from zukunft.panel import Panel

from .charts import PALETTE, altair, axis, bars, chart, line, time_tooltip
from .data import PlotOptions, plot_data, require

if TYPE_CHECKING:
    from altair import Chart, TopLevelMixin

    from zukunft.outliers import Detector


def demand_classes(data: Panel | Frame, **options: Unpack[PlotOptions]) -> TopLevelMixin:
    """Classify demand by average interval and squared coefficient of variation.

    Dashed lines separate classes when the observations span a threshold.

    Parameters
    ----------
    data
        A panel or a frame of observations.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> panel = zk.datasets.synthetic(2, 40, h=5).train
    >>> if find_spec("altair"):
    ...     chart = demand_classes(panel)
    """
    if isinstance(data, Panel):
        options.setdefault("keys", data.keys)
        data = data.profile()
    df = plot_data(data, **options)
    require(df, "adi", "cv2")
    df = df.filter(pl.col("adi").is_finite() & pl.col("cv2").is_finite())
    adi_limit, cv2_limit = 1.32, 0.49
    interval = pl.col("adi") > adi_limit
    variable = pl.col("cv2") > cv2_limit
    df = df.with_columns(
        pl.when(interval & variable)
        .then(pl.lit("Lumpy"))
        .when(interval)
        .then(pl.lit("Intermittent"))
        .when(variable)
        .then(pl.lit("Erratic"))
        .otherwise(pl.lit("Smooth"))
        .alias("class")
    )
    alt = altair()
    classes = ["Smooth", "Erratic", "Intermittent", "Lumpy"]
    legend = alt.Legend(
        orient="top",
        labelFontSize=12,
        labelColor="#334155",
        values=[c for c in classes if c in df["class"]],
    )
    note = f"Class boundaries at ADI {adi_limit} and CV² {cv2_limit}"
    if df.is_empty():
        legend = None
        note = "No series with both ADI and CV² available"
    points = (
        chart(df, "Demand classes", subtitle=note)
        .mark_point(filled=True, size=94, opacity=0.85, stroke="white", strokeWidth=1, clip=True)
        .encode(
            x=alt.X(
                "adi:Q",
                title="Average demand interval (ADI)",
                axis=axis(tickCount=6),
                scale=alt.Scale(zero=False, padding=10),
            ),
            y=alt.Y(
                "cv2:Q",
                title="Squared coefficient of variation (CV²)",
                axis=axis(tickCount=6),
                scale=alt.Scale(zero=False, padding=10),
            ),
            color=alt.Color(
                "class:N",
                title=None,
                legend=legend,
                scale=alt.Scale(domain=classes, range=PALETTE[:4]),
            ),
            shape=alt.Shape(
                "class:N",
                title=None,
                legend=legend,
                scale=alt.Scale(
                    domain=classes, range=["circle", "triangle-up", "square", "diamond"]
                ),
            ),
            tooltip=[
                alt.Tooltip("_name:N", title="Series"),
                alt.Tooltip("class:N", title="Demand class"),
                alt.Tooltip("adi:Q", title="ADI", format=".4~g"),
                alt.Tooltip("cv2:Q", title="CV²", format=".4~g"),
            ],
        )
        .interactive()
    )
    rule = alt.Chart(alt.Data(values=[{}])).mark_rule(strokeDash=[5, 4], color="#64748b", clip=True)
    layers = []
    if df.select(interval.n_unique()).item() > 1:
        layers.append(rule.encode(x=alt.datum(adi_limit)))
    if df.select(variable.n_unique()).item() > 1:
        layers.append(rule.encode(y=alt.datum(cv2_limit)))
    return alt.layer(*layers, points)


def gaps(data: Panel | Frame, **options: Unpack[PlotOptions]) -> Chart:
    """Count missing grid positions for each series.

    Parameters
    ----------
    data
        A panel or a frame of observations.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> panel = zk.datasets.synthetic(2, 40, h=5).train
    >>> if find_spec("altair"):
    ...     chart = gaps(panel)
    """
    if isinstance(data, Panel):
        options.setdefault("keys", data.keys)
        data = data.validate()
    df = plot_data(data, **options)
    require(df, "gaps")
    return bars(df, "Missing time steps", "gaps")


def outliers(
    data: Panel | Frame, detector: Detector | None = None, **options: Unpack[PlotOptions]
) -> TopLevelMixin:
    """Mark observations flagged by a detector.

    Parameters
    ----------
    data
        A panel or a frame of observations.
    detector
        Detection rule for panel input. Defaults to a seven-step Hampel filter.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> panel = zk.datasets.synthetic(2, 40, h=5).train
    >>> if find_spec("altair"):
    ...     chart = outliers(panel)
    """
    if isinstance(data, Panel):
        from zukunft.outliers import detect, hampel

        options.setdefault("keys", data.keys)
        options.setdefault("time", data.time)
        data = detect(data, detector or hampel(7))
    df = plot_data(data, **options)
    require(df, "is_outlier")
    alt = altair()
    note = (
        "Diamonds mark flagged observations" if df["is_outlier"].any() else "No outliers detected"
    )
    curve = line(df, "Outliers", "actual", subtitle=note)
    tooltip = [
        alt.Tooltip("_name:N", title="Series"),
        time_tooltip(df),
        alt.Tooltip("actual:Q", title="Outlier", format=".4~g"),
    ]
    for bound in ("lower", "upper"):
        if bound in df:
            tooltip.append(alt.Tooltip(f"{bound}:Q", title=f"{bound.title()} bound", format=".4~g"))
    dots = (
        alt.Chart(curve.data)
        .transform_filter(alt.datum.is_outlier)
        .mark_point(
            shape="diamond",
            color=PALETTE[1],
            size=150,
            filled=True,
            opacity=1,
            stroke="white",
            strokeWidth=1.5,
            clip=True,
        )
        .encode(
            x=curve.encoding.x,
            y=curve.encoding.y,
            tooltip=tooltip,
        )
    )
    return curve + dots
