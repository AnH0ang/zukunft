"""Detect observations outside a model's rolling forecast interval."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import polars as pl
from attrs import field, frozen

from zukunft.frames import qname
from zukunft.panel import Panel

from .detection import Detector

if TYPE_CHECKING:
    from zukunft.tuning import Procedure

__all__ = ["model"]


@frozen
class ModelDetector(Detector):
    kind = "model"
    fc: Procedure
    quantiles: tuple[float, ...] = field(converter=tuple)

    def __attrs_post_init__(self) -> None:
        if len(self.quantiles) != 2 or not 0 < self.quantiles[0] < self.quantiles[1] < 1:
            raise ValueError("model detector requires two increasing quantiles in (0,1).")

    def bounds(self, panel: Panel) -> pl.LazyFrame:
        from zukunft.evaluation import backtest
        from zukunft.splits import expanding

        n = panel.profile()["length"].min()
        if not isinstance(n, int) or n < 3:
            raise ValueError("model detector needs at least three observations per series.")
        bounds = backtest(
            self.fc,
            panel,
            expanding(h=1, folds=n - 2),
            quantiles=self.quantiles,
        )
        if bounds["model"].n_unique() != 1:
            raise ValueError(
                "model detector requires exactly one model. Select a single forecaster."
            )
        low, high = map(qname, self.quantiles)
        return bounds.lazy().with_columns(
            pl.col(low).alias("lower"),
            pl.col(high).alias("upper"),
            ((pl.col(high) - pl.col(low)) / 2).alias("_zk_spread"),
        )


def model(fc: Procedure, quantiles: Sequence[float] = (0.025, 0.975)) -> ModelDetector:
    """Flag observations outside a forecaster's one-step prediction interval.

    Parameters
    ----------
    fc
        Forecaster containing one model.
    quantiles
        Lower and upper probabilities delimiting its prediction interval.

    Returns
    -------
    Detector
        A backtest-based detector.

    Examples
    --------
    >>> import zukunft as zk
    >>> detector = model(zk.Forecaster({"last": zk.models.Naive()}))
    """
    return ModelDetector(fc, quantiles)
