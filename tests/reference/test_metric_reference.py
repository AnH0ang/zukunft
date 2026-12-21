"""Parity of point, scaled, interval and decision metrics against utilsforecast."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import zukunft as zk

DATA = Path(__file__).with_name("data")


@pytest.mark.parametrize("lazy", [False, True])
def test_score_vectors(lazy: bool) -> None:
    config = json.loads((DATA / "metrics_manifest.json").read_text())
    panel = pl.read_parquet(DATA / "metrics_inputs.parquet")
    expected = pl.read_parquet(DATA / "metrics.parquet")
    cutoff = config["cutoff"]
    history = zk.Panel(
        panel.select("unique_id", "ds", "y"), keys="unique_id", time="ds", target="y", freq="1i"
    )
    test = panel.filter(pl.col("ds") > cutoff).rename({"y": "actual"})
    rows = pl.concat(
        [
            test.with_columns(model=pl.lit(model), pred=pl.col(model)).drop("baseline")
            for model in ("pred", "baseline")
        ]
    ).with_columns(cutoff=pl.lit(cutoff, dtype=pl.Int64))
    m = zk.metrics
    metrics = [
        m.mae(),
        m.mse(),
        m.rmse(),
        m.bias(),
        m.mape(),
        m.smape(),
        m.wape(),
        m.mase(config["season"]),
        m.rmsse(config["season"]),
        m.coverage(0.1, 0.9),
        m.winkler(0.1, 0.9),
        m.skill("baseline"),
        m.pinball(),
        m.crps(),
        m.cost(under=3, over=1),
    ]
    assert set(expected.columns) == {"unique_id", *(score.name for score in metrics)}
    result = zk.evaluate(
        rows.lazy() if lazy else rows, metrics, by=["unique_id", "model"], panel=history
    )
    actual = result.lazy().filter(pl.col("model") == "pred").sort("unique_id").collect()
    assert actual["unique_id"].equals(expected["unique_id"])
    for score in metrics:
        np.testing.assert_allclose(
            actual[score.name], expected[score.name], rtol=1e-12, atol=0.0, err_msg=score.name
        )
