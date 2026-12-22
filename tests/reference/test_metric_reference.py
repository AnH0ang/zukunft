"""Parity of point, scaled, interval and decision metrics against utilsforecast."""

from __future__ import annotations

import json
from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft import metrics as m

DATA = Path(__file__).with_name("data")


def reference_metrics(season: int) -> list[zk.Metric]:
    return [
        m.mae(),
        m.mse(),
        m.rmse(),
        m.bias(),
        m.smape(),
        m.wape(),
        m.mape(),
        m.mase(season),
        m.rmsse(season),
        m.coverage(0.1, 0.9),
        m.winkler(0.1, 0.9),
        m.skill("baseline"),
        m.pinball(),
        m.crps(),
        m.cost(under=3, over=1),
    ]


def test_score_vectors() -> None:
    config = json.loads((DATA / "metrics_manifest.json").read_text())
    panel = pl.read_parquet(DATA / "metrics_inputs.parquet")
    expected = pl.read_parquet(DATA / "metrics.parquet")
    cutoff = config["cutoff"]
    history = zk.Panel(
        panel.select("unique_id", "ds", "y"), keys="unique_id", time="ds", target="y", freq="1i"
    )
    rows = (
        panel.filter(pl.col("ds") > cutoff)
        .rename({"y": "actual"})
        .unpivot(
            ["pred", "baseline"],
            index=pl.exclude("pred", "baseline"),
            variable_name="model",
            value_name="forecast",
        )
        .rename({"forecast": "pred"})
        .with_columns(cutoff=pl.lit(cutoff, dtype=pl.Int64))
    )

    scores = zk.evaluate(
        rows, reference_metrics(config["season"]), by=["unique_id", "model"], panel=history
    )
    actual = scores.filter(model="pred").drop("model").sort("unique_id")

    assert_frame_equal(actual, expected, rel_tol=1e-12, abs_tol=0.0)
