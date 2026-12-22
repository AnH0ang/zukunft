"""Estimate local bounds with rolling windows or seasonal decomposition."""

from __future__ import annotations

from abc import abstractmethod

import polars as pl
from attrs import Attribute, field, frozen

from zukunft.frames.plugins import numerical
from zukunft.panel import Length, Panel, steps

from .detection import Detector

__all__ = ["hampel", "zscore", "stl"]


@frozen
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

    def validate(self, _: Attribute[Length], length: Length) -> None:
        if self.sigmas <= 0 or (isinstance(length, int) and length < 1):
            raise ValueError(f"{self.kind} requires a positive length and sigmas.")


@frozen
class BaseRollingDetector(BaseLocalDetector):
    window: Length = field(validator=BaseLocalDetector.validate)

    @abstractmethod
    def statistics(self, y: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        """Return the rolling center and dispersion expressions."""

    def estimate(self, panel: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        width = steps(self.window, panel.freq)
        center, spread = self.statistics(pl.col("actual"))
        bounds = (
            frame.sort(*panel.keys, "__step")
            .rolling(
                "__step", period=f"{width}i", offset=f"-{width // 2 + 1}i", group_by=panel.keys
            )
            .agg(center.alias("pred"), spread.alias("_zk_spread"))
        )
        return frame.join(bounds, on=[*panel.keys, "__step"], how="left", nulls_equal=True)


@frozen
class Hampel(BaseRollingDetector):
    kind = "hampel"

    def statistics(self, y: pl.Expr) -> tuple[pl.Expr, pl.Expr]:
        median = y.median()
        return median, (y - median).abs().median() * 1.4826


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


@frozen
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


@frozen
class STL(BaseLocalDetector):
    kind = "stl"
    season: Length = field(validator=BaseLocalDetector.validate)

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
