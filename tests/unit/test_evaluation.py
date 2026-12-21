import polars as pl
import pytest

from zukunft import evaluation as ev
from zukunft import metrics as m
from zukunft import splits
from zukunft.metrics.probabilistic import CRPS, Pinball
from zukunft.metrics.relative import MASE, RMSSE, Skill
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

    from zukunft.forecaster.paths import draw_errors

    with pytest.raises(ValueError, match="residuals"):
        draw_errors(np.array([]), "normal", np.array([0.5]))


def test_actual_range_preserves_nanosecond_and_null_time():
    t = pl.Series("time", [None, 42, 43, 61], dtype=pl.Datetime("ns"))
    actual = pl.DataFrame({"id": [1] * 4, "time": t, "y": [2, 4, 6, 8]})
    panel = Panel(actual, keys="id", time="time", target="y", freq="1ns")
    for indices in [[2, 1, 2], [0, 3], []]:
        pred = actual.select("id", "time")[indices]
        assert ev.with_actual(pred, panel)["actual"].to_list() == [actual["y"][i] for i in indices]


@pytest.mark.parametrize("lazy", [False, True])
def test_metric_names_do_not_select_formulas(lazy):
    panel = Panel(
        pl.DataFrame({"id": [1] * 4, "t": range(4), "y": [0.0, 1.0, 4.0, 1000.0]}),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )
    rows = pl.DataFrame(
        {
            "id": [1, 1],
            "t": [3, 3],
            "cutoff": [2, 2],
            "model": ["a", "b"],
            "actual": [10.0, 10.0],
            "pred": [8.0, 6.0],
            "q0.5": [8.0, 6.0],
        }
    )
    scores = [
        m.rmsse().replace(name="weekly"),
        m.rmsse().replace(name="two", season=2),
        m.mase().replace(name="rmsse"),
        m.pinball().replace(name="loss"),
        m.crps().replace(name="distribution"),
        m.skill("a").replace(name="vs_a"),
        m.skill("b").replace(name="vs_b"),
    ]
    result = ev.evaluate(rows.lazy() if lazy else rows, scores, panel=panel)
    assert isinstance(result, pl.LazyFrame if lazy else pl.DataFrame)
    row = result.lazy().collect().row(0, named=True)
    assert row["weekly"] == pytest.approx(2 / 5**0.5)
    assert row["two"] == 0.5
    assert row["rmsse"] == 1.0
    assert row["loss"] == 1.0
    assert row["distribution"] == 2.0
    assert row["vs_a"] == 0.0
    assert row["vs_b"] == 0.5
    assert isinstance(scores[0], m.Metric)
    assert rows.with_columns(scale=pl.lit(5.0)).select(scores[0].expr).item() == pytest.approx(
        2**0.5
    )


def test_inferred_metrics_do_not_modify_the_shared_input_columns():
    rows = pl.DataFrame(
        {
            "id": [1, 1],
            "model": ["a", "b"],
            "actual": [10.0, 10.0],
            "pred": [8.0, 6.0],
            "q0.5": [8.0, 6.0],
            "_zk_pinball": [42.0, 42.0],
            "_benchmark": [30.0, 30.0],
        }
    )
    scores = [m.pinball(), m.crps(), m.skill("a"), pl.col("_zk_pinball").first()]
    result = ev.evaluate(rows, scores)
    assert result["_zk_pinball"].to_list() == [42.0, 42.0]
    assert result["skill"].to_list() == [0.0, -1.0]
    custom = m.skill("a").replace(expr=pl.col("_benchmark").first())
    assert ev.evaluate(rows, custom)["skill"].to_list() == [8.0, 8.0]
    inferred = m.Metric("inferred", pl.col("_zk_pinball").mean(), infer_quantiles=True)
    assert ev.evaluate(rows, inferred)["inferred"].to_list() == [1.0, 2.0]


@pytest.mark.parametrize("by", [None, "model"])
def test_custom_metrics_can_share_a_column_name_with_different_scales(by):
    panel = Panel(
        pl.DataFrame({"id": [1] * 3, "t": range(3), "y": [0.0, 1.0, 4.0]}),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )
    rows = pl.DataFrame({"id": [1], "cutoff": [2], "model": ["a"], "actual": [10.0], "pred": [8.0]})
    expr = ((pl.col("actual") - pl.col("pred")).abs() / pl.col("scale")).mean()
    metrics = [m.Metric("one", expr, season=1), m.mae(), m.Metric("two", expr, season=2)]
    with pytest.raises(ValueError, match="one requires panel"):
        ev.evaluate(rows, metrics, by=by)
    rows = rows.with_columns(scale=pl.lit(99.0))
    result = ev.evaluate(rows.lazy(), metrics, by=by, panel=panel).collect()
    assert result.select("one", "mae", "two").row(0) == (1.0, 2.0, 0.5)


def test_derived_metric_positional_arguments_and_expression_replacement():
    for metric in (MASE, RMSSE):
        score = metric("weekly", True, 7)
        assert score.season == 7
        assert score.expr.meta.output_name() == "weekly"
    assert Skill("relative", False, vs="last").direction == "maximize"
    for metric in (Pinball, CRPS):
        score = metric("loss", True, None, None, [0.9, 0.1])
        assert score.q == (0.1, 0.9)
        assert score.expr.meta.output_name() == "loss"
        custom = score.replace(expr=pl.col("pred").max())
        assert type(custom) is m.Metric
        assert custom.name == "loss"
        assert not custom.infer_quantiles


def test_quantile_metrics_use_their_own_levels_after_replacement():
    rows = pl.DataFrame({"actual": [10.0], "pred": [8.0], "q0.1": [8.0], "q0.9": [11.0]})
    low = m.pinball().replace(name="low", q=0.1)
    all_levels = m.crps([0.1]).replace(name="all", q=None)
    assert rows.select(low.expr).item() == pytest.approx(0.2)
    result = ev.evaluate(rows, [low, all_levels], by=None)
    assert result.columns == ["low", "all"]
    assert result.row(0) == pytest.approx((0.2, 0.3))
