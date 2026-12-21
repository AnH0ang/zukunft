"""Backtesting, scoring, and frame-level forecast operations."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import polars as pl

from . import metrics as mt
from ._utils import F, Frame, Names, collect, finish, identity, names, qcols, sink_batches, subset
from .splits import Split, expanding

if TYPE_CHECKING:
    from .panel import Panel

__all__ = ["backtest", "evaluate", "select", "with_actual", "weights", "combine", "override"]


def with_actual(pred: F, panel: Panel) -> F:
    """Attach the original target using a null-safe key and time join.

    Parameters
    ----------
    pred
        Forecast frame.
    panel
        Original panel containing actual observations.

    Returns
    -------
    DataFrame or LazyFrame
        The evaluation strategy follows the input frame.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> zk.with_actual(f.predict(), d.panel)['actual'].to_list()
    [417.0, 391.0]
    """
    keys = [*panel.keys, panel.time]
    source = panel.frame
    if isinstance(pred, pl.DataFrame) and len(pred) and not pred[panel.time].null_count():
        # Push the holdout range into the scan before building a join table.
        # Keep bounds in Polars so nanosecond timestamps retain their precision.
        t = pred[panel.time]
        low, high = t.to_frame().select(pl.all().min(), pl.all().max().name.suffix("_max"))
        source = source.filter(
            pl.col(panel.time).is_between(pl.lit(low).first(), pl.lit(high).first())
        )
    actual = source.select(*keys, pl.col(panel.target).cast(pl.Float64).alias("actual"))
    return collect(
        pred, pred.lazy().join(actual, on=keys, how="left", nulls_equal=True, maintain_order="left")
    )


def _with_static(frame: F, panel: Panel, by: Sequence[str]) -> F:
    """Attach requested group labels for the duration of a grouped operation."""
    columns = [c for c in by if c in panel.static and c not in frame.collect_schema()]
    if not columns:
        return frame
    labels = (
        panel._with_cutoff()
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


class _MetricInputs:
    """Attach the inputs requested by each score to one shared lazy plan."""

    def __init__(self, source: Frame, frame: pl.LazyFrame, panel: Panel | None):
        self.source = source
        self._base = frame
        self.frame = frame
        self.panel = panel
        self._columns: set[str] | None = None

    def fork(self) -> _MetricInputs:
        return _MetricInputs(self.source, self._base, self.panel)

    def _column(self, prefix: str) -> str:
        # Keep temporary columns independent of user labels and of each other.
        if self._columns is None:
            self._columns = set(self.frame.collect_schema())
        name = prefix
        while name in self._columns:
            name += "_"
        self._columns.add(name)
        return name

    def scale(self, season: int | str, error: Callable[[pl.Expr], pl.Expr]) -> pl.Expr:
        from .panel import steps

        column = self._column("_zk_scale")
        panel = self.panel
        assert panel is not None
        keys = list(panel.keys)
        diff = (
            pl.col(panel.target)
            .cast(pl.Float64)
            .diff(steps(season, panel.freq))
            .over(keys, order_by=panel.time)
        )
        history = panel.frame.select(*keys, panel.time, error(diff).alias("_error"))
        on = [*keys, "cutoff"]
        scales = (
            self._base.select(on)
            .unique()
            .join(history, on=keys, nulls_equal=True)
            .filter(pl.col(panel.time) <= pl.col("cutoff"))
            .group_by(on)
            .agg(pl.col("_error").mean().alias(column))
        )
        self.frame = self.frame.join(scales, on=on, how="left", nulls_equal=True)
        return pl.col(column)

    def benchmark(self, vs: str) -> pl.Expr:
        column = self._column("_zk_benchmark")
        on = [k for k in identity(self.source) if k != "model"]
        ref = (
            self.source.lazy()
            .filter(pl.col("model") == vs)
            .select(*on, pl.col("pred").alias(column))
        )
        self.frame = self.frame.join(ref, on=on, how="left", nulls_equal=True)
        return pl.col(column)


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
    group = names(by)
    if isinstance(metrics, (mt.Metric, pl.Expr)):
        metrics = [metrics]
    lf = bt.lazy().filter(pl.col("actual").is_not_null() & pl.col("pred").is_not_null())
    if panel is not None:
        lf = _with_static(lf, panel, group)
    shared = _MetricInputs(bt, lf, panel)
    plans: list[tuple[_MetricInputs, list[pl.Expr]]] = []
    for metric in metrics:
        if isinstance(metric, pl.Expr):
            inputs, expr = shared, metric
        elif isinstance(metric, mt.Metric):
            inputs, expr = metric._bind(shared)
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
    group = names(by)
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
    group = names(by)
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


def combine(pred: F, weights: Frame, name: str = "blend") -> F:
    """Apply member weights to points and each quantile on the original scale.

    Parameters
    ----------
    pred
        Member forecasts to combine.
    weights
        Frame containing model names, weights and optional group columns.
    name
        Name of the combined forecast.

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
    >>> zk.combine(bt, zk.weights(bt, zk.metrics.mae()))['model'][0]
    'blend'
    """
    by = [k for k in identity(pred) if k != "model"]
    on = [k for k in weights.collect_schema().names() if k != "weight"]
    lf = pred.lazy().join(weights.lazy(), on=on, nulls_equal=True)
    expressions = [(pl.col(c) * pl.col("weight")).sum().alias(c) for c in ["pred", *qcols(pred)]]
    if "actual" in pred.collect_schema():
        expressions.append(pl.col("actual").first())
    result = (
        lf.group_by(by).agg(*expressions).with_columns(model=pl.lit(name, dtype=pl.Categorical))
    )
    return collect(pred, result.select(pred.collect_schema().names()).sort(by))


def override(pred: F, frame: Frame, name: str = "override") -> F:
    """Append manually supplied point predictions as an additional model.

    Parameters
    ----------
    pred
        Original forecast frame.
    frame
        Manual values with matching identifiers and a pred column.
    name
        Name assigned to the manual model.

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
    >>> manual = bt.select('id', 'time', (pl.col('pred') + 1))
    >>> zk.override(bt, manual).height
    4
    """
    schema = pred.collect_schema()
    cols = frame.collect_schema().names()
    on = [k for k in identity(pred) if k != "model" and k in cols]
    if "pred" not in cols or not on:
        raise ValueError("override needs pred and identifying columns")
    base = pred.lazy().drop("model", "pred", *qcols(pred)).unique()
    extra = base.join(frame.lazy().select(*on, "pred"), on=on, nulls_equal=True).with_columns(
        model=pl.lit(name)
    )
    extra = extra.select(
        [
            (pl.col(k) if k in extra.collect_schema() else pl.lit(None)).cast(v).alias(k)
            for k, v in schema.items()
        ]
    )
    return collect(pred, pl.concat([pred.lazy(), extra]).sort(identity(pred)))


def _folds(
    fc: Any,
    panel: Panel,
    cv: Split | Frame | int,
    refit: bool | int = True,
    quantiles: Sequence[float] | None = None,
    insample: bool = False,
    h: int | str | None = None,
    gap: int | str | None = None,
    where: pl.Expr | None = None,
) -> Iterator[pl.DataFrame]:
    from .panel import offset, steps
    from .preprocessing import flags

    if isinstance(cv, int):
        if h is None:
            raise ValueError("integer cv requires h=")
        cv = expanding(h, cv)
    history = None
    if isinstance(cv, Split):
        if gap is not None:
            cv = cv.replace(gap=gap)
        cutoffs = cv.cutoffs(panel)
        h, gap, history = cv.h, cv.gap, cv.history
    else:
        cutoffs = cv.lazy().collect()
        if h is None:
            raise ValueError("custom cutoffs require h=")
    gap = steps(gap, panel.freq) if gap else 0
    horizon = steps(h, panel.freq) + gap
    if not isinstance(refit, bool) and (not isinstance(refit, int) or refit < 1):
        raise ValueError("backtest refit must be True, False or a positive integer")
    flagged = None
    if any(s.excludes_labels for s in getattr(fc, "preprocessing", ())):
        flagged = flags(fc.preprocessing, panel).collect()
    keyed = set(panel.keys) <= set(cutoffs.columns)
    if keyed and not getattr(fc, "is_local", False):
        raise ValueError("per-series cutoffs require local models")
    starts = None
    if (
        isinstance(cv, Split)
        and cv.folds > 1
        and not history
        and not getattr(fc, "preprocessing", ())
    ):
        # Split.cutoffs orders the origins from oldest to newest.
        starts = panel._expanding_starts(cutoffs["cutoff"][-1])
    fitted = None
    for i, fold in enumerate(cutoffs.sort("fold").partition_by("fold")):
        if keyed:
            keyed_frame = panel.frame.join(
                fold.lazy().drop("fold"), on=panel.keys, nulls_equal=True
            )
            train = panel.replace(
                frame=keyed_frame.with_columns(
                    pl.when(pl.col(panel.time) <= pl.col("cutoff"))
                    .then(pl.col(panel.target))
                    .alias(panel.target)
                ).drop("cutoff"),
                cutoff="series",
            ).as_of("series")
        else:
            c = fold["cutoff"].item()
            train = panel._fold(c, starts)
            if history:
                start = offset(
                    pl.lit(c, dtype=fold.schema["cutoff"]), -steps(history, panel.freq), panel.freq
                )
                train = train.replace(frame=train.frame.filter(pl.col(panel.time) > start))
        fit_now = i == 0 or bool(refit and i % int(refit) == 0)
        if fit_now:
            fitted = fc.fit(train, h=horizon, quantiles=quantiles)
        assert fitted is not None
        pred = fitted.predict(data=None if fit_now else train, where=where).filter(
            pl.col("step") > gap
        )
        if insample:
            history_pred = fitted.insample().drop("actual", strict=False)
            if where is not None:
                selected = subset(train, where).frame.select(panel.keys).unique().collect()
                history_pred = history_pred.join(
                    selected, on=panel.keys, how="semi", nulls_equal=True
                )
            pred = pl.concat([pred, history_pred], how="diagonal_relaxed")
        out = with_actual(pred, panel)
        if flagged is not None:
            out = (
                out.join(flagged, on=[*panel.keys, panel.time], how="left", nulls_equal=True)
                .with_columns(
                    pl.when(~pl.col("_zk_flag").fill_null(False))
                    .then(pl.col("actual"))
                    .alias("actual")
                )
                .drop("_zk_flag")
            )
        yield out.with_columns(fold=pl.lit(fold["fold"][0], dtype=pl.UInt32))


@overload
def backtest(
    fc: Any,
    panel: Panel,
    cv: Split | Frame | int,
    refit: bool | int = True,
    quantiles: Sequence[float] | None = None,
    *,
    gap: int | str | None = None,
    h: int | str | None = None,
    insample: bool = False,
    where: pl.Expr | None = None,
    sink: None = None,
    log: Callable | None = None,
) -> pl.DataFrame: ...
@overload
def backtest(
    fc: Any,
    panel: Panel,
    cv: Split | Frame | int,
    refit: bool | int = True,
    quantiles: Sequence[float] | None = None,
    *,
    gap: int | str | None = None,
    h: int | str | None = None,
    insample: bool = False,
    where: pl.Expr | None = None,
    sink: str | Path | None = None,
    log: Callable | None = None,
) -> Frame: ...
def backtest(
    fc: Any,
    panel: Panel,
    cv: Split | Frame | int,
    refit: bool | int = True,
    quantiles: Sequence[float] | None = None,
    *,
    gap: int | str | None = None,
    h: int | str | None = None,
    insample: bool = False,
    where: pl.Expr | None = None,
    sink: str | Path | None = None,
    log: Callable | None = None,
) -> Frame:
    """Forecast each cutoff and attach raw actuals and the fold number.

    Parameters
    ----------
    fc
        Forecast procedure.
    panel
        Panel containing the original observations.
    cv
        Split or frame of custom cutoffs.
    refit
        True for every fold, False for a single fit, or a positive interval.
    quantiles
        Requested probability levels.
    gap
        Unscored steps between a cutoff and the evaluation period.
    h
        Forecast horizon for custom cutoffs.
    insample
        Include fitted one-step predictions.
    where
        Optional predicate over keys and static columns.
    sink
        Directory for Parquet batches. Supplying a directory returns a lazy scan.
    log
        Callback receiving each scored fold.

    Returns
    -------
    DataFrame or LazyFrame
        Forecasts with actuals and fold numbers, or a scan when sinking.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> bt = zk.backtest(fc, d.panel, zk.splits.holdout(2))
    >>> bt['actual'].to_list()
    [390.0, 432.0]
    """

    def results_by_fold() -> Iterator[pl.DataFrame]:
        for fold in _folds(fc, panel, cv, refit, quantiles, insample, h, gap, where):
            if log is not None:
                log(fold)
            yield fold

    if sink is not None:
        scan = sink_batches((finish(fold, panel) for fold in results_by_fold()), panel, sink)
        return scan.sort(*panel.keys, "model", "cutoff", panel.time, "fold")
    results = list(results_by_fold())
    if not results:
        raise ValueError("backtest requires at least one fold")
    return finish(pl.concat(results), panel, sink)
