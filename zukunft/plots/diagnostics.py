"""Inspect model features, forecast errors and quantile calibration."""

from __future__ import annotations

from typing import TYPE_CHECKING, Unpack

import polars as pl

from zukunft import metrics
from zukunft.evaluation import evaluate
from zukunft.frames import Frame, Names, qcols

from .charts import altair, axis, bars, chart, line, series_color, trajectory
from .data import ForecastData, PlotOptions, Selection, plot_data, require

if TYPE_CHECKING:
    from altair import Chart, TopLevelMixin

    from zukunft.forecaster import Fitted

_DEFAULT_METRIC = metrics.mae()


def importance(data: Frame | Fitted, **options: Unpack[PlotOptions]) -> Chart:
    """Rank feature importances across forecast steps.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"model": ["reg"], "feature": ["lag"], "importance": [1.]})
    >>> if find_spec("altair"):
    ...     chart = importance(result)
    """
    df = plot_data(data, source="importance", **options)
    require(df, "feature", "importance")
    frame = (
        df.group_by("_name", "feature")
        .agg(pl.col("importance").mean())
        .with_columns(_label=pl.concat_str("_name", "feature", separator=" · "))
    )
    return bars(frame, "Feature importance", "importance", "_label")


def residuals(data: Frame | Fitted, **options: Unpack[PlotOptions]) -> Chart:
    """Show signed one-step errors over time.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> if find_spec("altair"):
    ...     chart = residuals(result)
    """
    df = plot_data(data, source="residuals", **options)
    if "residual" not in df:
        df = df.with_columns(residual=pl.col("actual") - pl.col("pred"))
    return line(df, "Residuals", "residual")


def accuracy(
    data: ForecastData,
    metric: metrics.Metric = _DEFAULT_METRIC,
    *,
    by: Names = "model",
    **options: Unpack[Selection],
) -> Chart:
    """Compare model scores by horizon.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    metric
        Score to compute or read from a frame of scores.
    by
        Grouping columns. Defaults to model.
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
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> if find_spec("altair"):
    ...     chart = accuracy(result)
    """
    frame = plot_data(data, by=by, source="insample", **options)
    if metric.name not in frame:
        scores = evaluate(frame, metric, by=["_name", "step"], panel=getattr(data, "panel", None))
        frame = scores.with_columns(_line=pl.col("_name"))
    return line(frame, "Accuracy by step", metric.name, x="step", points=True)


def leaderboard(
    data: ForecastData,
    metric: metrics.Metric = _DEFAULT_METRIC,
    *,
    by: Names = "model",
    **options: Unpack[Selection],
) -> Chart:
    """Rank models using the supplied metric's direction.

    Parameters
    ----------
    data
        A forecast result or compatible diagnostic frame.
    metric
        Score to compute or read from a frame of scores.
    by
        Grouping columns. Defaults to model.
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
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> if find_spec("altair"):
    ...     chart = leaderboard(result)
    """
    frame = plot_data(data, by=by, source="insample", **options)
    if metric.name not in frame:
        scores = evaluate(frame, metric, by="_name", panel=getattr(data, "panel", None))
        frame = scores.with_columns(_line=pl.col("_name"))
    direction = "Lower is better" if metric.lower_is_better else "Higher is better"
    return bars(
        frame,
        "Model ranking",
        metric.name,
        descending=not metric.lower_is_better,
        subtitle=direction,
    )


def calibration(data: Frame, *, by: Names = "model", **options: Unpack[Selection]) -> TopLevelMixin:
    """Compare empirical quantile frequencies with the identity line.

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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> if find_spec("altair"):
    ...     chart = calibration(result)
    """
    df = plot_data(data, by=by, **options)
    qs = qcols(df)
    if not qs:
        raise ValueError("calibration needs forecasts with quantiles")
    frame = (
        df.group_by("_name")
        .agg((pl.col("actual") <= pl.col(q)).mean().alias(q) for q in qs)
        .unpivot(index="_name", variable_name="nominal", value_name="observed")
        .with_columns(pl.col("nominal").str.strip_prefix("q").cast(pl.Float64))
    )
    alt = altair()
    probability = alt.Scale(domain=[0, 1], nice=False)
    ticks = axis(format=".0%", tickCount=5)
    reference = (
        alt.Chart(alt.Data(values=[{}]))
        .mark_rule(strokeDash=[6, 4], color="#64748B", strokeWidth=1.5)
        .encode(x=alt.datum(0), y=alt.datum(0), x2=alt.datum(1), y2=alt.datum(1))
    )
    color = series_color(frame)
    observed = (
        chart(frame, "Quantile calibration", subtitle="The dashed line shows perfect calibration")
        .properties(width=340, height=340)
        .encode(
            x=alt.X("nominal:Q", title="Forecast quantile", scale=probability, axis=ticks),
            y=alt.Y("observed:Q", title="Observed frequency", scale=probability, axis=ticks),
            color=color,
            tooltip=[
                alt.Tooltip("_name:N", title="Group"),
                alt.Tooltip("nominal:Q", title="Forecast quantile", format=".2%"),
                alt.Tooltip("observed:Q", title="Observed frequency", format=".2%"),
            ],
        )
    )
    return reference + trajectory(observed, color, single=len(qs) == 1, points=True)
