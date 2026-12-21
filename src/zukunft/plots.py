"""Altair charts for zukunft panels, fitted models and result frames.

Use where to filter data, by to choose grouping columns, n to limit series and
worst to rank them by a metric or by MAE when set to True.
"""

from __future__ import annotations

import json
from importlib import import_module
from typing import Any

import polars as pl

from . import metrics
from ._utils import names, qcols
from .evaluation import evaluate
from .panel import Panel

__all__ = [
    "series",
    "seasonal",
    "decomposition",
    "acf",
    "demand_classes",
    "gaps",
    "importance",
    "residuals",
    "backtest",
    "accuracy",
    "leaderboard",
    "calibration",
    "forecast",
    "paths",
    "scenarios",
    "sweep",
    "hierarchy",
    "outliers",
]


def _alt() -> Any:
    try:
        return import_module("altair")
    except ImportError as e:
        raise ImportError("Install zukunft[plots] for Altair charts") from e


def _chart(df: pl.DataFrame, title: str) -> Any:
    alt = _alt()
    return alt.Chart(alt.Data(values=json.loads(df.write_json())), title=title).properties(
        width=520, height=270
    )


def _require(df: pl.DataFrame, *columns: str) -> None:
    missing = [name for name in columns if name not in df]
    if missing:
        raise ValueError(f"Plot needs columns {missing}, check the input frame")


def _data(
    data: Any,
    *,
    where: pl.Expr | None = None,
    n: int | None = None,
    worst: metrics.Metric | bool | int = False,
    by: Any = None,
    time: str | None = None,
    target: str | None = None,
    keys: Any = None,
    source: str = "predict",
    samples: int = 50,
) -> pl.DataFrame:
    panel = data if isinstance(data, Panel) else getattr(data, "panel", None)
    if panel is not None:
        keys = list(panel.keys)
        time = panel.time
    if isinstance(data, Panel):
        target = data.target
        data = data.frame
    elif panel is not None:
        data = getattr(data, source)(samples) if source == "sample" else getattr(data, source)()
    if where is not None:
        data = data.filter(where)
    df = data.collect() if isinstance(data, pl.LazyFrame) else data
    if not isinstance(df, pl.DataFrame):
        raise TypeError("Pass a Panel, a Fitted object or a Polars frame")
    if target is not None and target in df and target != "actual":
        df = df.rename({target: "actual"})
    if time is None:
        barrier = next((x for x in ("model", "actual", "pred") if x in df), None)
        if barrier and df.columns.index(barrier) > 0:
            time = df.columns[df.columns.index(barrier) - 1]
    if keys is None and time is not None and time in df:
        keys = df.columns[: df.columns.index(time)]
    group = [c for c in names(keys) if c in df]
    if where is not None and df.is_empty():
        raise ValueError("No rows selected, change where")
    if group and (n is not None or worst):
        selected = df.select(group).unique().sort(group)
        if worst:
            metric = worst if isinstance(worst, metrics.Metric) else metrics.mae()
            _require(df, "pred", "actual")
            scores = evaluate(df, [metric], by=group, panel=panel)
            selected = scores.sort(metric.name, descending=metric.lower_is_better, nulls_last=True)
            if type(worst) is int:
                n = worst
        if n is not None:
            if n < 1:
                raise ValueError("n must be positive")
            df = df.join(selected.head(n), on=group, how="semi", nulls_equal=True)
    split = (
        names(by)
        if by is not None
        else group + [s for s in ("model", "scenario") if s in df and s not in group]
    )
    _require(df, *split)

    def label(cols: list[str]) -> pl.Expr:
        return (
            pl.concat_str([pl.col(c).cast(pl.String).fill_null("∅") for c in cols], separator=" · ")
            if cols
            else pl.lit("Series")
        )

    line = list(
        dict.fromkeys(
            [
                *group,
                *split,
                *[s for s in ("model", "scenario", "sample", "fold", "cutoff") if s in df],
            ]
        )
    )
    df = df.with_columns(_name=label(split), _line=label(line), _series=label(group))
    if time is not None and time in df:
        df = df.with_columns(pl.col(time).alias("_time"))
    return df


def _line(
    df: pl.DataFrame,
    title: str,
    y: str,
    *,
    x: str = "_time",
    bands: bool = False,
    points: bool = False,
    opacity: float = 1,
) -> Any:
    alt = _alt()
    _require(df, x, y)
    kind = "temporal" if df.schema[x].is_temporal() else "quantitative"
    xlabel = {"_time": "Time", "period": "Step in season", "factor": "Factor"}.get(
        x, x.capitalize()
    )
    ylabel = {"pred": "Forecast", "actual": "Value", "acf": "Autocorrelation"}.get(
        y, y.capitalize()
    )
    qs = qcols(df)
    if bands and len(qs) >= 2:
        df = df.with_columns(_lower=pl.col(qs[0]), _upper=pl.col(qs[-1]))
    chart = _chart(df, title).encode(
        x=alt.X(field=x, type=kind, title=xlabel, scale=alt.Scale(zero=False)),
        color=alt.Color("_name:N", title=None, scale=alt.Scale(scheme="tableau10")),
        detail="_line:N",
        tooltip=[
            alt.Tooltip("_name:N", title="Series"),
            alt.Tooltip(field=x, type=kind, title=xlabel),
            alt.Tooltip(field=y, type="quantitative", title=ylabel, format=".4~g"),
        ],
    )
    curve = chart.mark_line(point=points, opacity=opacity).encode(
        y=alt.Y(field=y, type="quantitative", title=ylabel, scale=alt.Scale(zero=False))
    )
    if bands:
        if len(qs) >= 2:
            region = chart.mark_area(opacity=0.16).encode(
                y=alt.Y("_lower:Q", title=ylabel), y2="_upper:Q"
            )
            curve = region + curve
        if "actual" in df:
            observed = (
                _chart(df, title)
                .mark_line(color="#333c4d", strokeDash=[4, 3])
                .encode(x=alt.X(field=x, type=kind), y="actual:Q", detail="_series:N")
            )
            curve = observed + curve
    return curve.interactive()


def series(data: Any, **options: Any) -> Any:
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
    frame = _data(data, **options)
    return _line(frame, "Series", "actual" if "actual" in frame else "pred")


def seasonal(data: Any, season: int, **options: Any) -> Any:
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
    df = _data(data, **options).sort("_name", "_time")
    index = pl.int_range(pl.len()).over("_name")
    df = df.with_columns(
        period=1 + index % season, _line=pl.concat_str("_name", (index // season).cast(pl.String))
    )
    return _line(
        df,
        "Seasonal profiles",
        "actual" if "actual" in df else "pred",
        x="period",
        points=True,
        opacity=0.66,
    )


def decomposition(data: Any, season: int | None = None, **options: Any) -> Any:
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
    df = _data(data, source="components", **options)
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
    return _line(df, "Decomposition", "value")


def acf(data: Any, lags: int = 20, **options: Any) -> Any:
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
    df = _data(data, source="residuals", **options).sort("_name", "_time")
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
        _chart(frame, "Autocorrelation")
        .mark_bar()
        .encode(
            x="lag:O",
            y="acf:Q",
            color="_name:N",
            xOffset="_name:N",
            tooltip=["_name:N", "lag:O", "acf:Q"],
        )
    )


def demand_classes(data: Any, **options: Any) -> Any:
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
    df = _data(data, **options)
    _require(df, "adi", "cv2")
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
        _chart(df, "Demand classes")
        .mark_circle(size=68)
        .encode(
            x="adi:Q", y="cv2:Q", color="class:N", tooltip=["_name:N", "adi:Q", "cv2:Q", "class:N"]
        )
        .interactive()
    )


def _bars(
    df: pl.DataFrame, title: str, score: str, label: str = "_name", descending: bool = True
) -> Any:
    alt = _alt()
    return (
        _chart(df, title)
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


def gaps(data: Any, **options: Any) -> Any:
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
    df = _data(data, **options)
    _require(df, "gaps")
    return _bars(df, "Missing time steps", "gaps")


def importance(data: Any, **options: Any) -> Any:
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
    df = _data(data, source="importance", **options)
    _require(df, "feature", "importance")
    frame = (
        df.group_by("_name", "feature")
        .agg(pl.col("importance").mean())
        .with_columns(_label=pl.concat_str("_name", "feature", separator=" · "))
    )
    return _bars(frame, "Feature importance", "importance", "_label")


def residuals(data: Any, **options: Any) -> Any:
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
    df = _data(data, source="residuals", **options)
    if "residual" not in df:
        df = df.with_columns(residual=pl.col("actual") - pl.col("pred"))
    return _line(df, "Residuals", "residual")


def backtest(data: Any, **options: Any) -> Any:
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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> if find_spec("altair"):
    ...     chart = backtest(result)
    """
    df = _data(data, **options)
    _require(df, "actual", "fold")
    return _line(df, "Rolling forecasts", "pred", bands=True, points=True)


def _scores(
    data: Any, metric: metrics.Metric, by: Any, by_step: bool, options: dict[str, Any]
) -> pl.DataFrame:
    frame = _data(data, by=by, source="insample", **options)
    if metric.name in frame:
        return frame
    groups = ["_name"] + (["step"] if by_step else [])
    panel = getattr(data, "panel", None)
    scores = evaluate(frame, [metric], by=groups, panel=panel)
    return scores.with_columns(_line=pl.col("_name"))


def accuracy(
    data: Any, metric: metrics.Metric = metrics.mae(), *, by: Any = "model", **options: Any
) -> Any:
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
    return _line(
        _scores(data, metric, by, True, options),
        "Accuracy by step",
        metric.name,
        x="step",
        points=True,
    )


def leaderboard(
    data: Any, metric: metrics.Metric = metrics.mae(), *, by: Any = "model", **options: Any
) -> Any:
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
    return _bars(
        _scores(data, metric, by, False, options),
        "Model ranking",
        metric.name,
        descending=not metric.lower_is_better,
    )


def calibration(data: Any, *, by: Any = "model", **options: Any) -> Any:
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
    df = _data(data, by=by, **options)
    qs = qcols(df)
    if not qs:
        raise ValueError("calibration needs forecasts with quantiles")
    frame = pl.concat(
        [
            df.group_by("_name")
            .agg((pl.col("actual") <= pl.col(q)).mean().alias("observed"))
            .with_columns(nominal=pl.lit(float(q[1:])))
            for q in qs
        ]
    )
    alt = _alt()
    chart = _chart(frame, "Quantile calibration").encode(
        x=alt.X("nominal:Q", scale=alt.Scale(domain=[0, 1]))
    )
    return chart.mark_line(strokeDash=[4, 4], color="gray").encode(y="nominal:Q") + chart.mark_line(
        point=True
    ).encode(y=alt.Y("observed:Q", scale=alt.Scale(domain=[0, 1])), color="_name:N")


def forecast(data: Any, **options: Any) -> Any:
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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> if find_spec("altair"):
    ...     chart = forecast(result)
    """
    return _line(_data(data, **options), "Forecast", "pred", bands=True, points=True)


def paths(data: Any, **options: Any) -> Any:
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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> result = result.with_columns(sample=pl.lit(1))
    >>> if find_spec("altair"):
    ...     chart = paths(result)
    """
    df = _data(data, source="sample", **options)
    _require(df, "sample")
    return _line(df, "Sample paths", "pred", opacity=0.18)


def scenarios(data: Any, **options: Any) -> Any:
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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> result = result.with_columns(scenario=pl.lit("price_x0.9"))
    >>> if find_spec("altair"):
    ...     chart = scenarios(result)
    """
    df = _data(data, **options)
    _require(df, "scenario")
    return _line(df, "Scenarios", "pred", bands=True, points=True)


def sweep(data: Any, *, by: Any = "model", **options: Any) -> Any:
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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> result = result.with_columns(scenario=pl.lit("price_x0.9"))
    >>> if find_spec("altair"):
    ...     chart = sweep(result)
    """
    df = _data(data, by=by, **options)
    _require(df, "scenario")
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
    return _line(result, "Response to a multiplier", "pred", x="factor", points=True)


def hierarchy(data: Any, **options: Any) -> Any:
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

    Examples
    --------
    >>> import zukunft as zk
    >>> from importlib.util import find_spec
    >>> result = pl.DataFrame({"id": [1, 1], "t": [1, 2], "model": ["m", "m"],
    ...     "step": [1, 2], "pred": [4., 5.], "actual": [5., 5.], "fold": [0, 0],
    ...     "q0.1": [3., 4.], "q0.9": [5., 6.]})
    >>> result = result.with_columns(level=pl.lit("store"))
    >>> if find_spec("altair"):
    ...     chart = hierarchy(result)
    """
    df = _data(data, **options)
    _require(df, "level")
    frame = df.group_by("_time", "model", "level").agg(pl.col("pred").sum())
    frame = frame.with_columns(_name=pl.concat_str("model", "level", separator=" · ")).with_columns(
        _line=pl.col("_name")
    )
    return _line(frame, "Hierarchy totals", "pred", points=True)


def outliers(data: Any, detector: Any = None, **options: Any) -> Any:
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
        from .outliers import detect, hampel

        options.setdefault("keys", data.keys)
        options.setdefault("time", data.time)
        data = detect(data, detector or hampel(7))
    df = _data(data, **options)
    _require(df, "is_outlier")
    flagged = df.filter(pl.col("is_outlier"))
    kind = "T" if df.schema["_time"].is_temporal() else "Q"
    dots = (
        _chart(flagged, "Outliers")
        .mark_point(color="#d34225", size=86, filled=True)
        .encode(x=f"_time:{kind}", y="actual:Q")
    )
    return _line(df, "Outliers", "actual") + dots
