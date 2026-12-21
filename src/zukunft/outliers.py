"""Detect unusual observations without changing the source panel."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import polars as pl

from ._expressions import numerical
from ._utils import Spec, qname
from .panel import Length, Panel, steps

__all__ = ["hampel", "zscore", "stl", "model", "detect"]


@dataclass(frozen=True)
class Detector(Spec):
    """Threshold or forecast interval for historical observations."""

    kind: str
    window: Length = 7
    sigmas: float = 3.0
    season: Length = 7
    fc: Any = None
    quantiles: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.sigmas <= 0 or any(
            isinstance(v, int) and v < 1 for v in (self.window, self.season)
        ):
            raise ValueError(f"{self.kind} requires a positive length and sigmas.")


def hampel(window: Length = 7, sigmas: float = 3) -> Detector:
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
    return Detector("hampel", window=window, sigmas=sigmas)


def zscore(window: Length = 7, sigmas: float = 3) -> Detector:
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
    return Detector("zscore", window=window, sigmas=sigmas)


def stl(season: Length, sigmas: float = 3) -> Detector:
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
    return Detector("stl", season=season, sigmas=sigmas)


def model(fc: Any, quantiles: Sequence[float] = (0.025, 0.975)) -> Detector:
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
    if len(quantiles) != 2 or not 0 < quantiles[0] < quantiles[1] < 1:
        raise ValueError("model detector requires two increasing quantiles in (0,1).")
    return Detector("model", fc=fc, quantiles=tuple(quantiles))


def _detect(panel: Panel, detector: Detector) -> pl.LazyFrame:
    keys = panel.keys
    t = panel.time
    y = pl.col("actual")
    pred = pl.col("pred")
    spread = pl.col("_zk_spread")
    frame = (
        panel._indexed()
        .filter(pl.col("__step") <= 0)
        .select(*keys, t, pl.col(panel.target).cast(pl.Float64).alias("actual"), "__step")
    )
    if detector.kind == "model":
        from . import backtest, splits

        n = panel.profile()["length"].min()
        if not isinstance(n, int) or n < 3:
            raise ValueError("model detector needs at least three observations per series.")
        bounds = backtest(
            detector.fc,
            panel,
            splits.expanding(h=1, folds=int(n) - 2),
            quantiles=detector.quantiles,
        )
        if bounds["model"].n_unique() != 1:
            raise ValueError(
                "model detector requires exactly one model. Select a single forecaster."
            )
        low, high = map(qname, detector.quantiles)
        frame = bounds.lazy().with_columns(
            pl.col(low).alias("lower"),
            pl.col(high).alias("upper"),
            ((pl.col(high) - pl.col(low)) / 2).alias("_zk_spread"),
        )
    else:
        if detector.kind == "stl":
            season = steps(detector.season, panel.freq)
            seasonal = numerical(y, "stl_seasonal", scalar=False, season=season).over(
                keys, order_by=t
            )
            frame = frame.with_columns(seasonal.alias("_zk_part"))
            part = pl.col("_zk_part")
            trend = (
                (y - part)
                .rolling_median(2 * season + 1, min_samples=1, center=True)
                .over(keys, order_by=t)
            )
            frame = frame.with_columns((trend + part).alias("pred"))
            mad = (y - pred).abs().median().over(keys)
            frame = frame.with_columns((mad * 1.4826).alias("_zk_spread"))
        else:
            width = steps(detector.window, panel.freq)
            if detector.kind == "hampel":
                avg = y.median()
                std = (y - avg).abs().median() * 1.4826
            else:
                avg = y.mean()
                std = y.std(ddof=0)
            bounds = (
                frame.sort(*keys, "__step")
                .rolling("__step", period=f"{width}i", offset=f"-{width // 2 + 1}i", group_by=keys)
                .agg(avg.alias("pred"), std.alias("_zk_spread"))
            )
            frame = frame.join(bounds, on=[*keys, "__step"], how="left", nulls_equal=True)
        width_expr = detector.sigmas * spread
        frame = frame.with_columns(
            (pred - width_expr).alias("lower"), (pred + width_expr).alias("upper")
        )
    score = pl.when(y == pred).then(0.0).otherwise((y - pred).abs() / spread)
    return frame.select(
        *keys,
        t,
        "actual",
        "pred",
        "lower",
        "upper",
        score.alias("score"),
        ((y < pl.col("lower")) | (y > pl.col("upper"))).fill_null(False).alias("is_outlier"),
    ).sort(*keys, t)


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
    return _detect(panel, detector).collect()
