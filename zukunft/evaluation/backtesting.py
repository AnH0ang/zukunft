"""Roll the forecast origin forward and score observations against the original panel."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, overload

import polars as pl

from ..base.frames import F, Frame, collect, finish, sink_batches, subset
from ..splits import Split, expanding

if TYPE_CHECKING:
    from ..panel import Panel
    from ..tuning import Procedure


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


def iter_folds(
    fc: Procedure,
    panel: Panel,
    cv: Split | Frame | int,
    refit: bool | int = True,
    quantiles: Sequence[float] | None = None,
    insample: bool = False,
    h: int | str | None = None,
    gap: int | str | None = None,
    where: pl.Expr | None = None,
    log: Callable[[pl.DataFrame], object] | None = None,
) -> Iterator[pl.DataFrame]:
    """Yield forecasts and actuals for each fold in order of fold number."""
    from ..panel import offset, steps
    from ..preprocessing import flags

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
    stages = getattr(fc, "preprocessing", ())
    if any(s.excludes_labels for s in stages):
        flagged = flags(stages, panel).collect()
    keyed = set(panel.keys) <= set(cutoffs.columns)
    if keyed and not getattr(fc, "is_local", False):
        raise ValueError("per-series cutoffs require local models")
    starts = None
    if isinstance(cv, Split) and cv.folds > 1 and not history and not stages:
        # Split.cutoffs orders the origins from oldest to newest.
        starts = panel.expanding_starts(cutoffs["cutoff"][-1])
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
            train = panel.fold(c, starts)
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
        result = out.with_columns(fold=pl.lit(fold["fold"][0], dtype=pl.UInt32))
        if log is not None:
            log(result)
        yield result


@overload
def backtest(
    fc: Procedure,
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
    log: Callable[[pl.DataFrame], object] | None = None,
) -> pl.DataFrame: ...
@overload
def backtest(
    fc: Procedure,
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
    log: Callable[[pl.DataFrame], object] | None = None,
) -> Frame: ...
def backtest(
    fc: Procedure,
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
    log: Callable[[pl.DataFrame], object] | None = None,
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
    folds = iter_folds(
        fc, panel, cv, refit, quantiles, insample=insample, h=h, gap=gap, where=where, log=log
    )
    if sink is not None:
        scan = sink_batches((finish(fold, panel) for fold in folds), panel, sink)
        return scan.sort(*panel.keys, "model", "cutoff", panel.time, "fold")
    results = list(folds)
    if not results:
        raise ValueError("backtest requires at least one fold")
    return finish(pl.concat(results), panel)
