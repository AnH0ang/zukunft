"""Explore observations, seasonal cycles and serial dependence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

import polars as pl

from ..base.frames import Frame
from ..panel import Panel
from .charts import chart, line
from .data import ForecastData, PlotOptions, plot_data

if TYPE_CHECKING:
    from altair import Chart

    from ..forecaster import Fitted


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
    df = plot_data(data, **options).sort("_name", "_time")
    index = pl.int_range(pl.len()).over("_name")
    df = df.with_columns(
        period=1 + index % season, _line=pl.concat_str("_name", (index // season).cast(pl.String))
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
        df = df.sort("_name", "_time").with_columns(
            trend=pl.col("actual").rolling_mean(season, center=True, min_samples=1).over("_name"),
            phase=pl.int_range(pl.len()).over("_name") % season,
        )
        df = df.with_columns(
            seasonal=(pl.col("actual") - pl.col("trend")).mean().over("_name", "phase")
        )
        df = df.with_columns(remainder=pl.col("actual") - pl.col("trend") - pl.col("seasonal"))
    parts = [c for c in ("trend", "seasonal", "covariates", "remainder") if c in df]
    df = df.unpivot(parts, index=["_time", "_name", "_line"]).with_columns(
        _name=pl.concat_str("_name", "variable", separator=" · "),
        _line=pl.concat_str("_line", "variable"),
    )
    return line(df, "Decomposition", "value")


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
    df = plot_data(data, source="residuals", **options).sort("_name", "_time")
    y = pl.col("residual" if "residual" in df else "actual")
    z = y - y.mean()
    frame = (
        df.group_by("_name")
        .agg(
            ((z * z.shift(k)).sum() / z.pow(2).sum().replace(0, None)).alias(str(k))
            for k in range(1, lags + 1)
        )
        .unpivot(index="_name", variable_name="lag", value_name="acf")
        .with_columns(pl.col("lag").cast(pl.UInt32))
    )
    return (
        chart(frame, "Autocorrelation")
        .mark_bar()
        .encode(
            x="lag:O",
            y="acf:Q",
            color="_name:N",
            xOffset="_name:N",
            tooltip=["_name:N", "lag:O", "acf:Q"],
        )
    )
