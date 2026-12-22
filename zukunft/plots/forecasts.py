"""Compare forecasts across folds, simulations, scenarios and hierarchy levels."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

import polars as pl

from zukunft.frames import Frame, Names

from .charts import forecast_lines, line
from .data import ForecastData, PathOptions, PlotOptions, Selection, plot_data, require

if TYPE_CHECKING:
    from altair import Chart, TopLevelMixin


def forecast(data: ForecastData, **options: Unpack[PlotOptions]) -> TopLevelMixin:
    """Plot point forecasts and the widest available quantile band.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.
    """
    return forecast_lines(plot_data(data, **options), "Forecast")


def backtest(data: Frame, **options: Unpack[PlotOptions]) -> TopLevelMixin:
    """Overlay fold forecasts and raw observations.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.
    """
    df = plot_data(data, **options)
    require(df, "actual", "fold")
    return forecast_lines(df, "Rolling forecasts")


def paths(data: ForecastData, **options: Unpack[PathOptions]) -> Chart:
    """Plot individual simulated trajectories.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.
    """
    df = plot_data(data, source="sample", **options)
    require(df, "sample")
    return line(df, "Sample paths", "pred", opacity=0.18)


def scenarios(data: Frame, **options: Unpack[PlotOptions]) -> TopLevelMixin:
    """Compare named future scenarios on the same axis.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.
    """
    df = plot_data(data, **options)
    require(df, "scenario")
    return forecast_lines(df, "Scenarios")


def sweep(data: Frame, *, by: Names = "model", **options: Unpack[Selection]) -> Chart:
    """Sum forecasts over the horizon for each swept multiplier.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    by
        Grouping columns. Defaults to model.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.
    """
    df = plot_data(data, by=by, **options)
    require(df, "scenario")
    frame = df.with_columns(
        factor=pl.col("scenario")
        .cast(pl.String)
        .str.extract(r"_x([^_]+)$", 1)
        .cast(pl.Float64, strict=False)
    )
    result = (
        frame.drop_nulls("factor")
        .group_by("_name", "factor")
        .agg(pl.col("pred").sum())
        .with_columns(_line=pl.col("_name"))
    )
    if not len(result):
        raise ValueError("sweep needs scenarios named by zk.scenarios.sweep")
    return line(result, "Response to a multiplier", "pred", x="factor", points=True)


def hierarchy(data: ForecastData, **options: Unpack[PlotOptions]) -> Chart:
    """Compare totals by level of a hierarchy.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    **options
        Supply where, n and worst to select series.

    Returns
    -------
    altair.TopLevelMixin
        A Vega-Lite chart ready to display or save.
    """
    df = plot_data(data, **options)
    require(df, "level")
    frame = df.group_by("_time", "model", "level").agg(pl.col("pred").sum())
    frame = frame.with_columns(_name=pl.concat_str("model", "level", separator=" · ")).with_columns(
        _line=pl.col("_name")
    )
    return line(frame, "Hierarchy totals", "pred", points=True)
