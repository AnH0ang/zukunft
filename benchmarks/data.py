"""Matched competition inputs and untimed forecast scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

import zukunft as zk
from zukunft import datasets


@dataclass(frozen=True)
class Data:
    all: pl.DataFrame
    h: int
    season: int
    folds: int = 1
    m4: bool = False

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


def load(dataset: str, suite: str, sample: int | None) -> Data:
    """Align the last training observation at zero for every library."""
    name, _, group = dataset.partition(".")
    raw = datasets.vn1() if name == "vn1" else datasets.monash(f"{name}_{group}")
    h, season = raw.h, raw.season
    folds = 5 if suite == "backtest" else 1
    rows = raw.panel.frame.sort("id", "time").with_columns(n=pl.len().over("id"))
    if suite == "neural":
        rows = rows.filter(pl.col("n") >= 4 * h)
    elif suite == "backtest":
        rows = rows.filter(pl.col("n") >= h * folds + max(2 * season, 8))
    if sample:
        rows = rows.filter(pl.col("id").rank("dense") <= sample)
    ds = pl.int_range(pl.len()).over("id") - pl.col("n").cast(pl.Int64) + 1 + h
    calendar = pl.col("time").dt.month() if name == "vn1" else ds % season
    frame = rows.select(
        unique_id=pl.col("id").rank("dense").cast(pl.Int64),
        ds=ds,
        y=pl.col("y").cast(pl.Float64),
        calendar=calendar.cast(pl.Float64),
    ).collect()
    if frame.is_empty() or (sample and frame["unique_id"].n_unique() != sample):
        raise ValueError(f"Insufficient eligible series in {dataset}")
    return Data(frame, h, season, folds, name == "m4")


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


def accuracy(data: Data, result: pl.DataFrame) -> dict[str, float | None]:
    """Score each series at each cutoff using the public metrics."""
    h = data.h
    keys = ["unique_id", "ds"]
    held = data.all.filter(pl.col("ds") > h * (1 - data.folds)).select(
        *keys, actual="y", cutoff=((pl.col("ds") - 1) // h) * h
    )
    pred = result.select(*keys, "pred").sort(keys)
    if (
        not pred.select(keys).equals(held.select(keys))
        or not pred["pred"].is_finite().fill_null(False).all()
    ):
        raise ValueError("Expected one finite prediction per holdout row")

    def scores(values):
        metrics = zk.evaluate(
            held.with_columns(pred=values),
            [zk.metrics.mase(data.season), zk.metrics.smape()],
            by=["unique_id", "cutoff"],
            panel=data.panel(),
        )
        return metrics["mase"].mean(), 100 * metrics["smape"].mean()

    mase, smape = scores(pred["pred"])
    owa = None
    if data.m4:
        # Naive2 uses only observations available at the start of each fold.
        baselines = []
        for cutoff in range(h * (1 - data.folds), 1, h):
            train = data.all.filter(pl.col("ds") <= cutoff)
            samples = train.group_by("unique_id", maintain_order=True).agg("y")
            baselines.append([naive2(y.to_numpy(), data.season, h) for y in samples["y"]])
        # Frames are ordered by series, then by forecast time.
        a, b = scores(pl.Series(np.concatenate(baselines, axis=1).ravel()))
        if a and b and mase is not None:
            owa = (mase / a + smape / b) / 2
    return {"mase": mase, "smape": smape, "owa": owa}
