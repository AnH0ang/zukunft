"""Identify demand patterns, missing observations and outliers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

import polars as pl

from ..base.frames import Frame
from ..panel import Panel
from .charts import bars, chart, line
from .data import PlotOptions, plot_data, require

if TYPE_CHECKING:
    from altair import Chart, TopLevelMixin

    from ..outliers import Detector


def demand_classes(data: Panel | Frame, **options: Unpack[PlotOptions]) -> Chart:
    """Classify demand by average interval and squared coefficient of variation.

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
    interval = pl.col("adi") > 1.32
    variable = pl.col("cv2") > 0.49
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
    return (
        chart(df, "Demand classes")
        .mark_circle(size=68)
        .encode(
            x="adi:Q", y="cv2:Q", color="class:N", tooltip=["_name:N", "adi:Q", "cv2:Q", "class:N"]
        )
        .interactive()
    )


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
        from ..outliers import detect, hampel

        options.setdefault("keys", data.keys)
        options.setdefault("time", data.time)
        data = detect(data, detector or hampel(7))
    df = plot_data(data, **options)
    require(df, "is_outlier")
    flagged = df.filter(pl.col("is_outlier"))
    kind = "T" if df.schema["_time"].is_temporal() else "Q"
    dots = (
        chart(flagged, "Outliers")
        .mark_point(color="#d34225", size=86, filled=True)
        .encode(x=f"_time:{kind}", y="actual:Q")
    )
    return line(df, "Outliers", "actual") + dots
