"""Combine named forecasts or append manually supplied predictions."""

from __future__ import annotations

import polars as pl

from zukunft.frames import Frame, collect, identity, qcols


def combine[F: Frame](pred: F, weights: Frame, name: str = "blend") -> F:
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


def override[F: Frame](pred: F, frame: Frame, name: str = "override") -> F:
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
