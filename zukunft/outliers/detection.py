"""Compute flags and outlier scores from the detector's bounds."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar, Self

import polars as pl
from attrs import evolve, frozen

from zukunft.panel import Panel

__all__ = ["detect"]


@frozen
class Detector(ABC):
    """Threshold or forecast interval for historical observations."""

    kind: ClassVar[str]

    def replace(self, **changes: object) -> Self:
        """Return a detector with the selected settings changed."""
        return evolve(self, **changes)

    @abstractmethod
    def bounds(self, panel: Panel) -> pl.LazyFrame:
        """Estimate the center, spread and upper and lower bounds."""

    def detect(self, panel: Panel) -> pl.LazyFrame:
        """Build the score and outlier flag from the estimated bounds."""
        y, pred = pl.col("actual"), pl.col("pred")
        score = pl.when(y == pred).then(0.0).otherwise((y - pred).abs() / pl.col("_zk_spread"))
        return (
            self.bounds(panel)
            .select(
                *panel.keys,
                panel.time,
                "actual",
                "pred",
                "lower",
                "upper",
                score.alias("score"),
                ((y < pl.col("lower")) | (y > pl.col("upper")))
                .fill_null(False)
                .alias("is_outlier"),
            )
            .sort(*panel.keys, panel.time)
        )


def detect(panel: Panel, detector: Detector) -> pl.DataFrame:
    """Compute historical bounds, scores and outlier flags.

    Parameters
    ----------
    panel
        Series to examine.
    detector
        Configured outlier detection rule.

    Returns
    -------
    pl.DataFrame
        Keys, timestamp, actual, prediction, bounds, score and is_outlier.

    Examples
    --------
    >>> from zukunft.outliers import hampel
    >>> panel = Panel(pl.DataFrame({"k": [1,1,1], "t": [1,2,3], "y": [2,20,2]}),
    ...               keys="k", time="t", target="y", freq="1i")
    >>> detect(panel, hampel(3))["is_outlier"].to_list()
    [False, True, False]
    """
    return detector.detect(panel).collect()
