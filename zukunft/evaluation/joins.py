"""Attach observed targets and group labels to forecasts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polars as pl

from zukunft.frames import Frame, collect

if TYPE_CHECKING:
    from zukunft.panel import Panel


def with_actual[F: Frame](pred: F, panel: Panel) -> F:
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


def with_static[F: Frame](frame: F, panel: Panel, by: Sequence[str]) -> F:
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
