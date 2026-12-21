import polars as pl
import pytest

from zukunft import evaluation as ev
from zukunft import metrics as m
from zukunft import splits
from zukunft.panel import Panel


def test_scores_and_origins():
    p = Panel(
        pl.DataFrame({"id": [1] * 6, "t": range(6), "y": [1, 2, 3, 4, 50, 60]}),
        keys="id",
        time="t",
        freq="1i",
        target="y",
    )
    assert splits.expanding(1, 2).cutoffs(p).rows() == [(0, 3), (1, 4)]
    raw = pl.DataFrame(
        {
            "id": [1, 1],
            "t": [4, 4],
            "cutoff": [3, 3],
            "model": ["a", "b"],
            "pred": [51.0, 48.0],
            "q0.1": [49.0, 45.0],
            "q0.9": [51.0, 49.0],
        }
    )
    bt = ev.with_actual(raw.lazy(), p)
    assert isinstance(bt, pl.LazyFrame)
    metrics = [
        m.mae(),
        m.mase(),
        m.rmsse(),
        m.mse(),
        m.coverage(0.1, 0.9),
        m.pinball(),
        m.crps(),
        m.skill("b"),
        m.winkler(0.1, 0.9),
    ]
    scores = ev.evaluate(bt, metrics, panel=p).collect()
    assert scores["mase"].to_list() == [1, 2]
    assert scores["rmsse"].to_list() == [1, 2]
    assert scores["skill"].to_list() == [0.5, 0]
    assert scores["pinball"][0] == pytest.approx(0.1)
    assert scores["crps"][0] == pytest.approx(0.2)
    assert ev.select(scores, m.coverage(0.1, 0.9))["model"].item() == "a"
    w = ev.weights(bt, m.mae())
    assert ev.combine(raw, w)["pred"].item() == pytest.approx(50)
    assert ev.override(raw, pl.DataFrame({"t": [4], "pred": [37.0]})).height == 3
    with pytest.raises(ValueError, match="panel"):
        ev.evaluate(bt, m.mase())


def test_draw_rejects_empty_innovation_pool():
    import numpy as np

    from zukunft._paths import _draw

    with pytest.raises(ValueError, match="residuals"):
        _draw(np.array([]), "normal", np.array([0.5]))


def test_actual_range_preserves_nanosecond_and_null_time():
    t = pl.Series("time", [None, 42, 43, 61], dtype=pl.Datetime("ns"))
    actual = pl.DataFrame({"id": [1] * 4, "time": t, "y": [2, 4, 6, 8]})
    panel = Panel(actual, keys="id", time="time", target="y", freq="1ns")
    for indices in [[2, 1, 2], [0, 3], []]:
        pred = actual.select("id", "time")[indices]
        assert ev.with_actual(pred, panel)["actual"].to_list() == [actual["y"][i] for i in indices]
