"""Shared input preparation, execution boundaries and accuracy scoring."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

import numpy as np
import polars as pl

import zukunft as zk
from zukunft import datasets

from ..suites import Cell


@dataclass(frozen=True)
class Data:
    all: pl.DataFrame
    h: int
    season: int

    @property
    def train(self) -> pl.DataFrame:
        return self.all.filter(pl.col("ds") <= 0)

    @property
    def test(self) -> pl.DataFrame:
        return self.all.filter(pl.col("ds") > 0)

    @property
    def lags(self) -> list[int]:
        return sorted({1, 2, self.season})

    def panel(self, *, calendar: bool = False) -> zk.Panel:
        return zk.Panel(
            self.all,
            keys="unique_id",
            time="ds",
            target="y",
            freq="1i",
            known=["calendar"] if calendar else [],
        )


def load(cell: Cell) -> Data:
    """Use one end-aligned integer index for equal fold boundaries across engines."""
    name, _, group = cell.dataset.partition(".")
    if name == "synthetic":
        raw = datasets.synthetic(n_series=cell.sample or 8, length=128, h=8, seed=82)
    else:
        loader = getattr(datasets, name)
        raw = loader(group) if group else loader()
    p = raw.panel
    season = raw.season
    if isinstance(season, (tuple, list)):
        season = season[0]
    h = int(raw.h)
    cols = [*p.keys, p.time]
    frame = p.frame.select(*cols, pl.col(p.target).alias("y")).sort(cols)
    # Backtests require a complete initial training window for every retained series.
    rows = frame.with_columns(n=pl.len().over(p.keys))
    min_rows = h * cell.folds + max(2 * season, 8)
    if cell.suite == "neural":
        min_rows = h + 3 * h
    if cell.suite == "backtest" or cell.suite == "neural":
        rows = rows.filter(pl.col("n") >= min_rows)
    if cell.sample:
        ids = rows.select(*p.keys).unique().sort(*p.keys).head(cell.sample)
        rows = rows.join(ids, on=p.keys, how="semi").sort(cols)
    ds = pl.int_range(pl.len()).over(p.keys) - pl.col("n").cast(pl.Int64) + 1 + h
    if p._dtype.is_temporal():
        calendar = (
            pl.col(p.time).dt.hour()
            if p.freq.endswith("h")
            else pl.col(p.time).dt.weekday()
            if p.freq.endswith("d")
            else pl.col(p.time).dt.month()
        )
    else:
        calendar = ds % season
    data = (
        rows.select(
            pl.struct(*p.keys).rank("dense").cast(pl.Int64).alias("unique_id"),
            ds.alias("ds"),
            pl.col("y").cast(pl.Float64),
            calendar.cast(pl.Float64).alias("calendar"),
        )
        .sort("unique_id", "ds")
        .collect()
    )
    if not len(data):
        raise ValueError(f"{cell.dataset} has no series long enough for {cell.folds} folds")
    return Data(data, h, season)


@dataclass
class Timed:
    result: pl.DataFrame | None
    fit: float
    predict: float


def time_call(
    fit: Callable[[], Any],
    predict: Callable[[Any], pl.DataFrame] | None = None,
    *,
    features: bool = False,
) -> Timed:
    start = perf_counter()
    state = fit()
    split = perf_counter()
    output = predict(state) if predict else state
    end = perf_counter()
    return Timed(None if features else output, split - start, end - split if predict else 0.0)


def regressor(cell: Cell):
    from lightgbm import LGBMRegressor

    return LGBMRegressor(
        random_state=82, n_jobs=cell.threads, verbosity=-1, n_estimators=5 if cell.smoke else 100
    )


def naive2(y: np.ndarray, m: int, h: int) -> np.ndarray:
    """M4 Naive2 benchmark, using the 90% seasonality test and ratio-to-moving-average."""
    flat = np.full(h, y[-1])
    if m <= 1 or len(y) < 2 * m or np.ptp(y) == 0:
        return flat
    z = y - y.mean()
    acf = np.array([z[:-j] @ z[j:] / (z @ z) for j in range(1, m + 1)])
    if abs(acf[-1]) <= 1.645 * np.sqrt((1 + 2 * (acf[:-1] @ acf[:-1])) / len(y)):
        return flat
    kernel = np.full(m, 1.0 / m)
    if m % 2 == 0:
        kernel = np.convolve(kernel, [0.5, 0.5])
    trend = np.convolve(y, kernel, mode="valid")
    if np.any(trend == 0):
        return flat
    radius = len(kernel) // 2
    ratios = y[radius:-radius] / trend
    indices = (np.arange(len(ratios)) + radius) % m
    seasonal = np.bincount(indices, weights=ratios, minlength=m) / np.bincount(indices, minlength=m)
    last = seasonal[(len(y) - 1) % m]
    if last == 0:
        return flat
    return y[-1] * seasonal[(np.arange(h) + len(y)) % m] / last


def accuracy(data: Data, result: pl.DataFrame, cell: Cell) -> dict[str, float | None]:
    """Average per-series errors, deriving each MASE denominator before its cutoff."""
    ids = ["unique_id", "ds"]
    y = pl.col("y")
    pred = result.select(*ids, "pred").sort(ids)
    if (
        pred.select(pl.struct(ids).is_duplicated().any()).item()
        or not pred["pred"].is_finite().fill_null(False).all()
    ):
        raise ValueError("benchmark predictions must be unique and finite")
    relative = pl.col("ds")
    held = data.all.filter(relative > data.h * (1 - cell.folds)).select(*ids, "y")
    scored = held.join(pred, on=ids, how="inner")
    if len(scored) != len(held) or len(pred) != len(held):
        raise ValueError("predicted rows do not match test rows")
    group = ["unique_id", "origin"]
    scales = []
    benchmarks = []
    for fold in range(cell.folds):
        origin = -fold * data.h
        train = data.all.filter(relative <= origin)
        scales.append(
            train.group_by("unique_id")
            .agg(y.diff(data.season).abs().mean().alias("scale"))
            .with_columns(origin=pl.lit(origin, dtype=pl.Int64))
        )
        if cell.dataset.startswith("m4."):
            samples = train.group_by("unique_id").agg("y")
            baseline = [naive2(v.to_numpy(), data.season, data.h) for v in samples["y"]]
            benchmarks.append(
                samples.select("unique_id")
                .with_columns(
                    pl.Series("baseline", np.stack(baseline)),
                    ds=pl.int_ranges(origin + 1, origin + data.h + 1),
                )
                .explode("baseline", "ds")
            )
    scored = scored.with_columns(origin=((relative - 1) // data.h) * data.h).join(
        pl.concat(scales), on=group
    )
    if benchmarks:
        scored = scored.join(pl.concat(benchmarks), on=ids)

    def scores(column: str) -> tuple[float | None, float | None]:
        prediction = pl.col(column)
        err = (y - prediction).abs()
        values = scored.group_by(group).agg(
            (err / pl.col("scale").replace(0, None)).mean().alias("mase"),
            (200 * err / (y.abs() + prediction.abs())).fill_nan(0).mean().alias("smape"),
        )
        return values["mase"].mean(), values["smape"].mean()

    mase, smape = scores("pred")
    owa = None
    if benchmarks:
        a, b = scores("baseline")
        if a and b and mase is not None and smape is not None:
            owa = (mase / a + smape / b) / 2
    return {"mase": mase, "smape": smape, "owa": owa}
