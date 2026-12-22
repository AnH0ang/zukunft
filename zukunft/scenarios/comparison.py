"""Compare scenario forecasts with a baseline or observed outcomes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict, Unpack, overload

import polars as pl

from zukunft.evaluation import with_actual
from zukunft.forecaster import Forecaster
from zukunft.frames import Frame, collect, identity
from zukunft.frames.output import finish
from zukunft.panel import Cutoff, Length, Panel

from .edits import Edits
from .forecasts import predict


def compare[F: Frame](pred: F, base: str = "base") -> F:
    """Add the difference from, and ratio to, a baseline scenario.

    Parameters
    ----------
    pred
        Forecasts with a scenario column.
    base
        Scenario used as the reference.

    Returns
    -------
    DataFrame or LazyFrame
        The input frame with delta and ratio columns. A zero baseline yields a null ratio.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> f = fc.fit(d.train, 2)
    >>> s = {'base': {}}
    >>> zk.scenarios.compare(zk.scenarios.predict(f, s))['delta'].sum()
    0.0
    """
    on = [c for c in identity(pred) if c != "scenario"]
    ref = pred.lazy().filter(pl.col("scenario") == base).select(*on, pl.col("pred").alias("_base"))
    out = pred.lazy().join(
        ref, on=on, how="left", nulls_equal=True, maintain_order="left", validate="m:1"
    )
    return collect(
        pred,
        out.with_columns(
            delta=pl.col("pred") - pl.col("_base"),
            ratio=pl.col("pred") / pl.col("_base").replace(0, None),
        ).drop("_base"),
    )


class Prediction(TypedDict, total=False):
    """Prediction options passed through by counterfactual."""

    quantiles: Sequence[float] | None
    models: Sequence[str] | None
    where: pl.Expr | None


@overload
def counterfactual(
    fc: Forecaster,
    panel: Panel,
    cutoff: Cutoff,
    edits: Edits,
    *,
    h: Length | None = None,
    sink: None = None,
    **kwargs: Unpack[Prediction],
) -> pl.DataFrame: ...
@overload
def counterfactual(
    fc: Forecaster,
    panel: Panel,
    cutoff: Cutoff,
    edits: Edits,
    *,
    h: Length | None = None,
    sink: str | Path | None = None,
    **kwargs: Unpack[Prediction],
) -> Frame: ...
def counterfactual(
    fc: Forecaster,
    panel: Panel,
    cutoff: Cutoff,
    edits: Edits,
    *,
    h: Length | None = None,
    sink: str | Path | None = None,
    **kwargs: Unpack[Prediction],
) -> Frame:
    """Fit at a historical cutoff and attach actuals to an edited forecast.

    Parameters
    ----------
    fc
        Forecast procedure.
    panel
        Panel containing the original observations.
    cutoff
        Last timestamp available for training.
    edits
        Alternative future values or expressions by column.
    h
        Length of the comparison period after the cutoff.
    sink
        Directory for Parquet batches. Supplying a directory returns a lazy scan.
    kwargs
        Additional prediction options such as quantiles, models and where.

    Returns
    -------
    DataFrame or LazyFrame
        An edited forecast with actuals and delta equal to pred minus actual.
        Supplying sink returns a scan of the written files.

    Examples
    --------
    >>> import zukunft as zk
    >>> d = zk.datasets.air_passengers()
    >>> fc = zk.Forecaster({"last": zk.models.Naive()})
    >>> zk.scenarios.counterfactual(fc, d.panel, d.train.cutoff, {}).height
    12
    """
    if h is None:
        p = panel.replace(cutoff=cutoff)
        h = (
            p.indexed()
            .filter(pl.col(p.target).is_not_null())
            .select(pl.col("__step").max())
            .collect()
            .item()
        )
    fit = fc.fit(panel.as_of(cutoff), h=h)
    result = with_actual(predict(fit, {"counterfactual": edits}, **kwargs), panel)
    return finish(result.with_columns(delta=pl.col("pred") - pl.col("actual")), panel, sink)
