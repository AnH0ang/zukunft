"""Evaluate metrics, rank models and estimate ensemble weights."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polars as pl

from .. import metrics as mt
from ..base.frames import F, Names, collect, name_tuple
from ..metrics.inputs import MetricInputs

if TYPE_CHECKING:
    from ..panel import Panel


def with_static(frame: F, panel: Panel, by: Sequence[str]) -> F:
    """Attach requested group labels for the duration of a grouped operation."""
    columns = [c for c in by if c in panel.static and c not in frame.collect_schema()]
    if not columns:
        return frame
    labels = (
        panel.with_cutoff()
        .filter(pl.col(panel.time) <= pl.col("cutoff"))
        .group_by(panel.keys)
        .agg(pl.col(c).drop_nulls().first() for c in columns)
    )
    return collect(
        frame,
        frame.lazy().join(
            labels, on=panel.keys, how="left", nulls_equal=True, maintain_order="left"
        ),
    )


def evaluate(
    bt: F,
    metrics: Sequence[mt.Metric | pl.Expr] | mt.Metric | pl.Expr,
    by: Names = "model",
    panel: Panel | None = None,
) -> F:
    """Pool observations in each group and evaluate all supplied score expressions.

    Parameters
    ----------
    bt
        Predictions with actual observations.
    metrics
        Metrics or named Polars aggregations.
    by
        Group columns, or None for one score.
    panel
        Source history for scaled metrics.

    Returns
    -------
    DataFrame or LazyFrame
        One row per group.

    Examples
    --------
    >>> evaluate(pl.DataFrame({"actual":[1,2],"pred":[0,3]}), mt.mae(), by=None).item()
    1.0
    """
    group = name_tuple(by)
    if isinstance(metrics, (mt.Metric, pl.Expr)):
        metrics = [metrics]
    lf = bt.lazy().filter(pl.col("actual").is_not_null() & pl.col("pred").is_not_null())
    if panel is not None:
        lf = with_static(lf, panel, group)
    shared = MetricInputs(bt, lf, panel)
    plans: list[tuple[MetricInputs, list[pl.Expr]]] = []
    for metric in metrics:
        if isinstance(metric, pl.Expr):
            inputs, expr = shared, metric
        elif isinstance(metric, mt.Metric):
            inputs, expr = metric.bind(shared)
            expr = expr.alias(metric.name)
        else:
            raise TypeError("evaluate expects Metric values or aliased Polars expressions")
        if not plans or plans[-1][0] is not inputs:
            plans.append((inputs, []))
        plans[-1][1].append(expr)

    # Built-ins share one aggregation. Separate plans are only needed for
    # user expressions that explicitly reference fixed auxiliary column names.
    result = None
    for inputs, exprs in plans or [(shared, [])]:
        if group:
            scores = inputs.frame.group_by(group).agg(exprs)
            result = scores if result is None else result.join(scores, on=group, nulls_equal=True)
        else:
            scores = inputs.frame.select(exprs)
            result = scores if result is None else result.join(scores, how="cross")
    assert result is not None
    return collect(bt, result.sort(group) if group else result)


def select(scores: F, metric: mt.Metric, by: Names = None) -> F:
    """Select the winning model in each group, breaking ties by name.

    Parameters
    ----------
    scores
        Evaluation results with one row per model and group.
    metric
        Score and optimization direction used to rank models.
    by
        Optional grouping columns.

    Returns
    -------
    DataFrame or LazyFrame
        The evaluation strategy follows the input frame.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> bt = zk.backtest(fc, d.panel, zk.splits.holdout(2))
    >>> m = zk.metrics.mae()
    >>> zk.select(zk.evaluate(bt, m), m)['model'].item()
    'last'
    """
    group = name_tuple(by)
    lf = (
        scores.lazy()
        .filter(pl.col(metric.name).is_finite())
        .sort([metric.name, "model"], descending=[not metric.lower_is_better, False])
    )
    return collect(
        scores, lf.unique(subset=group, keep="first").sort(group) if group else lf.head(1)
    )


def weights(
    bt: F,
    metric: mt.Metric,
    by: Names = None,
    panel: Panel | None = None,
    method: str = "inverse_error",
) -> F:
    """Estimate normalized inverse-error or winner-takes-all weights.

    Parameters
    ----------
    bt
        Out-of-fold predictions with actual observations.
    metric
        Metric used to estimate member weights.
    by
        Columns defining independent weight groups.
    panel
        Source of historical observations for scaled metrics.
    method
        Use inverse_error or best.

    Returns
    -------
    DataFrame or LazyFrame
        The evaluation strategy follows the input frame.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> bt = zk.backtest(fc, d.panel, zk.splits.holdout(2))
    >>> zk.weights(bt, zk.metrics.mae())['weight'].item()
    1.0
    """
    group = name_tuple(by)
    scores = evaluate(bt.lazy(), [metric], by=[*group, "model"], panel=panel)
    if method == "best":
        winners = select(scores, metric, by).select(*group, "model", pl.lit(1.0).alias("weight"))
        return collect(
            bt,
            scores.select(*group, "model")
            .join(winners, on=[*group, "model"], how="left", nulls_equal=True)
            .with_columns(pl.col("weight").fill_null(0.0)),
        )
    if method != "inverse_error" or not metric.lower_is_better:
        raise ValueError("inverse_error needs a lower-is-better metric, or choose method='best'")

    def total(expr: pl.Expr) -> pl.Expr:
        return expr.sum().over(group) if group else expr.sum()

    e = pl.col(metric.name)
    zero = (e == 0).cast(pl.Float64)
    inverse = 1 / e
    w = pl.when(total(zero) > 0).then(zero / total(zero)).otherwise(inverse / total(inverse))
    return collect(bt, scores.select(*group, "model", w.alias("weight")))
