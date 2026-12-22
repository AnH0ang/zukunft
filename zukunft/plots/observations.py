"""Explore observations, seasonal cycles and serial dependence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

import polars as pl

from zukunft.frames import Frame
from zukunft.panel import Panel

from .charts import altair, axis, chart, line, series_color
from .data import ForecastData, PlotOptions, plot_data

if TYPE_CHECKING:
    from altair import Chart

    from zukunft.forecaster import Fitted


def series(data: Panel | ForecastData, **options: Unpack[PlotOptions]) -> Chart:
    """Plot raw observations in timestamp order.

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
    ...     chart = series(panel)
    """
    frame = plot_data(data, **options)
    return line(frame, "Series", "actual" if "actual" in frame else "pred")


def seasonal(data: Panel | ForecastData, season: int, **options: Unpack[PlotOptions]) -> Chart:
    """Overlay consecutive seasons starting at step one.

    Parameters
    ----------
    data
        A panel or a frame of observations.
    season
        Steps per seasonal cycle.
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
    ...     chart = seasonal(panel, season=7)
    """
    if season < 1:
        raise ValueError("season must be positive")
    df = plot_data(data, **options).sort("_line", "_time")
    index = pl.int_range(pl.len()).over("_line")
    df = df.with_columns(
        period=1 + index % season, _line=pl.concat_str("_line", index // season, separator=" · ")
    )
    return line(
        df,
        "Seasonal profiles",
        "actual" if "actual" in df else "pred",
        x="period",
        points=True,
        opacity=0.66,
    )


def decomposition(
    data: Panel | Frame | Fitted, season: int | None = None, **options: Unpack[PlotOptions]
) -> Chart:
    """Compare fitted components or a centered moving average decomposition.

    Parameters
    ----------
    data
        A panel or a frame of observations.
    season
        Steps per cycle for raw observations. Omit for fitted components.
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
    ...     chart = decomposition(panel, season=7)
    """
    df = plot_data(data, source="components", **options)
    if "trend" not in df:
        if not season:
            raise ValueError("Provide season for decomposition of raw observations")
        df = df.sort("_line", "_time").with_columns(
            trend=pl.col("actual").rolling_mean(season, center=True, min_samples=1).over("_line"),
            phase=pl.int_range(pl.len()).over("_line") % season,
        )
        df = df.with_columns(
            seasonal=(pl.col("actual") - pl.col("trend")).mean().over("_line", "phase")
        )
        df = df.with_columns(remainder=pl.col("actual") - pl.col("trend") - pl.col("seasonal"))
    parts = [c for c in ("trend", "seasonal", "covariates", "remainder") if c in df]
    df = df.unpivot(parts, index=["_time", "_name", "_line"]).with_columns(
        _line=pl.concat_str("_line", "variable", separator=" · ")
    )
    alt = altair()
    return (
        line(df, "Decomposition", "value", bind_y=False)
        .properties(height=115)
        .encode(
            row=alt.Row(
                "variable:N",
                title=None,
                sort=parts,
                header=alt.Header(
                    labelExpr="upper(slice(datum.label, 0, 1)) + slice(datum.label, 1)",
                    labelOrient="top",
                    labelAnchor="start",
                    labelFontSize=12,
                    labelFontWeight="bold",
                    labelColor="#334155",
                ),
            ),
            y=alt.Y(
                "value:Q",
                title=None,
                scale=alt.Scale(zero=False),
                axis=axis(tickCount=3, baseline=True),
            ),
        )
        .resolve_scale(y="independent")
    )


def acf(data: Panel | Frame | Fitted, lags: int = 20, **options: Unpack[PlotOptions]) -> Chart:
    """Display within-series autocorrelation by lag.

    Parameters
    ----------
    data
        A panel or a frame of observations.
    lags
        Number of positive lags to display.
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
    ...     chart = acf(panel)
    """
    if lags < 1:
        raise ValueError("lags must be positive")
    df = plot_data(data, source="residuals", **options).sort("_line", "_time")
    y = pl.col("residual" if "residual" in df else "actual")
    z = y - y.mean()
    frame = (
        df.group_by("_name", "_line")
        .agg(
            pl.when((z * z.shift(k)).count() > 0)
            .then((z * z.shift(k)).sum() / z.pow(2).sum().replace(0, None))
            .alias(str(k))
            for k in range(1, lags + 1)
        )
        .unpivot(index=["_name", "_line"], variable_name="lag", value_name="acf")
        .drop_nulls("acf")
        .with_columns(pl.col("lag").cast(pl.UInt32))
    )
    alt = altair()
    note = "No valid lag pairs with nonzero variance" if frame.is_empty() else None
    return (
        chart(frame, "Autocorrelation", subtitle=note)
        .mark_bar()
        .encode(
            x=alt.X("lag:O", title="Lag", axis=axis(grid=False, labelAngle=0, labelOverlap=True)),
            y=alt.Y(
                "acf:Q",
                title="Correlation",
                scale=alt.Scale(domain=[-1, 1]),
                axis=axis(baseline=True, tickCount=5),
            ),
            color=series_color(frame),
            xOffset="_line:N",
            tooltip=[
                alt.Tooltip("_line:N", title="Series"),
                alt.Tooltip("lag:O", title="Lag"),
                alt.Tooltip("acf:Q", title="Autocorrelation", format=".3f"),
            ],
        )
    )
