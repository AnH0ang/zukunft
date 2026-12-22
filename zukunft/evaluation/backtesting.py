"""Roll the forecast origin forward and score observations against the original panel."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, overload

import polars as pl

from zukunft.frames import Frame
from zukunft.frames.batches import subset
from zukunft.frames.output import finish, sink_batches
from zukunft.panel import Length, Panel, offset, steps
from zukunft.preprocessing import flags
from zukunft.splits import Split, expanding

from .joins import with_actual

if TYPE_CHECKING:
    from zukunft.tuning import Procedure


def _training_panel(
    panel: Panel, fold: pl.DataFrame, starts: pl.DataFrame | None, history: Length | None
) -> Panel:
    if set(panel.keys) <= set(fold.columns):
        # Mask each series at its own cutoff before resolving the last observed label.
        rows = panel.frame.join(fold.lazy().drop("fold"), on=panel.keys, nulls_equal=True)
        visible = pl.col(panel.time) <= pl.col("cutoff")
        rows = rows.with_columns(pl.when(visible).then(pl.col(panel.target))).drop("cutoff")
        return panel.replace(frame=rows, cutoff="series").as_of("series")

    cutoff = fold["cutoff"].item()
    train = panel.fold(cutoff, starts)
    if not history:
        return train
    end = pl.lit(cutoff, dtype=fold.schema["cutoff"])
    start = offset(end, -steps(history, panel.freq), panel.freq)
    return train.replace(frame=train.frame.filter(pl.col(panel.time) > start))


def _exclude_flagged(forecasts: pl.DataFrame, flagged: pl.DataFrame, panel: Panel) -> pl.DataFrame:
    return (
        forecasts.join(flagged, on=[*panel.keys, panel.time], how="left", nulls_equal=True)
        .with_columns(pl.when(~pl.col("_zk_flag").fill_null(False)).then(pl.col("actual")))
        .drop("_zk_flag")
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
    if set(panel.keys) <= set(cutoffs.columns) and not getattr(fc, "is_local", False):
        raise ValueError("per-series cutoffs require local models")
    starts = None
    if isinstance(cv, Split) and cv.folds > 1 and not history and not stages:
        # Split.cutoffs orders the origins from oldest to newest.
        starts = panel.expanding_starts(cutoffs["cutoff"][-1])
    fitted = None
    for i, fold in enumerate(cutoffs.sort("fold").partition_by("fold")):
        train = _training_panel(panel, fold, starts, history)
        if fitted is None or (refit and i % refit == 0):
            fitted = fc.fit(train, h=horizon, quantiles=quantiles)
            pred = fitted.predict(where=where)
        else:
            pred = fitted.predict(data=train, where=where)
        pred = pred.filter(pl.col("step") > gap)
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
            out = _exclude_flagged(out, flagged, panel)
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
