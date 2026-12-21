"""Detect unusual observations without changing the source panel."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, ClassVar, Self

import polars as pl

from .base.expressions import numerical
from .base.frames import qname
from .panel import Length, Panel, steps

__all__ = ["hampel", "zscore", "stl", "model", "detect"]


@dataclass(frozen=True)
class Detector(ABC):
    """Threshold or forecast interval for historical observations."""

    kind: ClassVar[str]

    def replace(self, **changes: Any) -> Self:
        """Return a detector with the selected settings changed."""
        return replace(self, **changes)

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


@dataclass(frozen=True)
class BaseLocalDetector(Detector):
    sigmas: float

    @abstractmethod
    def estimate(self, panel: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        """Estimate a center and dispersion for each observation."""

    def bounds(self, panel: Panel) -> pl.LazyFrame:
        frame = (
            panel.indexed()
            .filter(pl.col("__step") <= 0)
            .select(
                *panel.keys,
                panel.time,
                pl.col(panel.target).cast(pl.Float64).alias("actual"),
                "__step",
            )
        )
        width = self.sigmas * pl.col("_zk_spread")
        return self.estimate(panel, frame).with_columns(
            (pl.col("pred") - width).alias("lower"), (pl.col("pred") + width).alias("upper")
        )

    def validate(self, length: Length) -> None:
        if self.sigmas <= 0 or (isinstance(length, int) and length < 1):
            raise ValueError(f"{self.kind} requires a positive length and sigmas.")


@dataclass(frozen=True)
class BaseRollingDetector(BaseLocalDetector):
    window: Length

    def __post_init__(self) -> None:
        self.validate(self.window)

    @abstractmethod
    def statistics(self, y: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        """Return the rolling center and dispersion expressions."""

    def estimate(self, panel: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        width = steps(self.window, panel.freq)
        avg, std = self.statistics(pl.col("actual"))
        bounds = (
            frame.sort(*panel.keys, "__step")
            .rolling(
                "__step", period=f"{width}i", offset=f"-{width // 2 + 1}i", group_by=panel.keys
            )
            .agg(avg.alias("pred"), std.alias("_zk_spread"))
        )
        return frame.join(bounds, on=[*panel.keys, "__step"], how="left", nulls_equal=True)


@dataclass(frozen=True)
class Hampel(BaseRollingDetector):
    kind = "hampel"

    def statistics(self, y: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        avg = y.median()
        return avg, (y - avg).abs().median() * 1.4826


def hampel(window: Length = 7, sigmas: float = 3) -> Hampel:
    """Compare each observation with its local median.

    Parameters
    ----------
    window
        Length of the centered window.
    sigmas
        Distance from the median in scaled median absolute deviations.

    Returns
    -------
    Detector
        A robust local detector.

    Examples
    --------
    >>> detector = hampel(28, 4)
    """
    return Hampel(sigmas, window)


@dataclass(frozen=True)
class ZScore(BaseRollingDetector):
    kind = "zscore"

    def statistics(self, y: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        return y.mean(), y.std(ddof=0)


def zscore(window: Length = 7, sigmas: float = 3) -> ZScore:
    """Compare observations with a centered rolling mean.

    Parameters
    ----------
    window
        Length of the local window.
    sigmas
        Distance from the local mean in standard deviations.

    Returns
    -------
    Detector
        A local z-score detector.

    Examples
    --------
    >>> detector = zscore(28, 3)
    """
    return ZScore(sigmas, window)


@dataclass(frozen=True)
class STL(BaseLocalDetector):
    kind = "stl"
    season: Length

    def __post_init__(self) -> None:
        self.validate(self.season)

    def estimate(self, panel: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        y = pl.col("actual")
        season = steps(self.season, panel.freq)
        seasonal = numerical(y, "stl_seasonal", scalar=False, season=season).over(
            panel.keys, order_by=panel.time
        )
        frame = frame.with_columns(seasonal.alias("_zk_part"))
        part = pl.col("_zk_part")
        trend = (
            (y - part)
            .rolling_median(2 * season + 1, min_samples=1, center=True)
            .over(panel.keys, order_by=panel.time)
        )
        frame = frame.with_columns((trend + part).alias("pred"))
        mad = (y - pl.col("pred")).abs().median().over(panel.keys)
        return frame.with_columns((mad * 1.4826).alias("_zk_spread"))


def stl(season: Length, sigmas: float = 3) -> STL:
    """Detect deviations from a seasonally adjusted trend.

    Parameters
    ----------
    season
        Length of one seasonal cycle.
    sigmas
        Threshold in units of robust residual scale.

    Returns
    -------
    Detector
        A seasonal detector.

    Examples
    --------
    >>> detector = stl(7)
    """
    return STL(sigmas, season)


@dataclass(frozen=True)
class ModelDetector(Detector):
    kind = "model"
    fc: Any
    quantiles: tuple[float, ...]

    def __post_init__(self) -> None:
        if len(self.quantiles) != 2 or not 0 < self.quantiles[0] < self.quantiles[1] < 1:
            raise ValueError("model detector requires two increasing quantiles in (0,1).")

    def bounds(self, panel: Panel) -> pl.LazyFrame:
        from . import backtest, splits

        n = panel.profile()["length"].min()
        if not isinstance(n, int) or n < 3:
            raise ValueError("model detector needs at least three observations per series.")
        bounds = backtest(
            self.fc,
            panel,
            splits.expanding(h=1, folds=int(n) - 2),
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


def model(fc: Any, quantiles: Sequence[float] = (0.025, 0.975)) -> ModelDetector:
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
    return ModelDetector(fc, tuple(quantiles))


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
    >>> panel = Panel(pl.DataFrame({"k": [1,1,1], "t": [1,2,3], "y": [2,20,2]}),
    ...               keys="k", time="t", target="y", freq="1i")
    >>> detect(panel, hampel(3))["is_outlier"].to_list()
    [False, True, False]
    """
    return detector.detect(panel).collect()
