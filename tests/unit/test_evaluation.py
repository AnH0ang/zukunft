import numpy as np
import polars as pl
import pytest

from zukunft import evaluation as ev
from zukunft import metrics as m
from zukunft.panel import Panel
from zukunft.uncertainty.sampling import draw_errors


@pytest.fixture
def panel():
    history = pl.DataFrame({"id": [1] * 4, "t": range(4), "y": [0.0, 1.0, 4.0, 10.0]})
    return Panel(history, keys="id", time="t", target="y", freq="1i")


@pytest.fixture
def forecasts():
    return pl.DataFrame(
        {
            "id": [1, 1],
            "t": [3, 3],
            "cutoff": [2, 2],
            "model": ["a", "b"],
            "actual": [10.0, 10.0],
            "pred": [8.0, 14.0],
            "q0.5": [8.0, 14.0],
        }
    )


def test_inverse_error_weights_balance_opposite_errors(forecasts):
    weights = ev.weights(forecasts, m.mae())
    blend = ev.combine(forecasts, weights)
    assert blend["pred"].item() == pytest.approx(10.0)


def test_override_adds_one_manual_forecast(forecasts):
    manual = pl.DataFrame({"t": [3], "pred": [11.0]})
    result = ev.override(forecasts, manual)
    assert result.select("model", "pred").rows() == [("a", 8.0), ("b", 14.0), ("override", 11.0)]


def test_draw_rejects_empty_innovation_pool():
    with pytest.raises(ValueError, match="residuals"):
        draw_errors(np.array([]), "normal", np.array([0.5]))


@pytest.mark.parametrize(
    "indices, expected",
    [
        pytest.param([2, 1, 2], [6, 4, 6], id="repeated-nanoseconds"),
        pytest.param([0, 3], [2, 8], id="null-time"),
    ],
)
def test_actual_range_preserves_nanosecond_and_null_time(indices, expected):
    t = pl.Series("time", [None, 42, 43, 61], dtype=pl.Datetime("ns"))
    actual = pl.DataFrame({"id": [1] * 4, "time": t, "y": [2, 4, 6, 8]})
    panel = Panel(actual, keys="id", time="time", target="y", freq="1ns")
    pred = actual.select("id", "time")[indices]

    result = ev.with_actual(pred, panel)

    assert result["actual"].to_list() == expected


def test_renaming_a_metric_preserves_its_formula_and_season(panel, forecasts):
    scores = [
        m.rmsse().replace(name="daily"),
        m.rmsse().replace(name="two_days", season=2),
        m.mase().replace(name="rmsse"),
    ]

    result = ev.evaluate(forecasts, scores, panel=panel)

    assert result["daily"][0] == pytest.approx(2 / 5**0.5)
    assert result["two_days"][0] == 0.5
    assert result["rmsse"][0] == 1.0


def test_skill_uses_each_metrics_own_benchmark(forecasts):
    scores = [m.skill("a").replace(name="vs_a"), m.skill("b").replace(name="vs_b")]

    result = ev.evaluate(forecasts, scores)

    assert result["vs_a"].to_list() == [0.0, -1.0]
    assert result["vs_b"].to_list() == [0.5, 0.0]


def test_inferred_metrics_preserve_existing_columns(forecasts):
    rows = forecasts.with_columns(_zk_pinball=pl.lit(42.0), _benchmark=pl.lit(30.0))
    inferred = m.Metric("inferred", pl.col("_zk_pinball").mean(), infer_quantiles=True)
    custom = m.skill("a").replace(name="ref", expr=pl.col("_benchmark").first())
    scores = [m.pinball(), m.skill("a"), pl.col("_zk_pinball").first(), custom, inferred]

    result = ev.evaluate(rows, scores)

    assert result["_zk_pinball"].to_list() == [42.0, 42.0]
    assert result["ref"].to_list() == [8.0, 8.0]
    assert result["inferred"].to_list() == [1.0, 2.0]


def test_scaled_metric_requires_a_panel(forecasts):
    with pytest.raises(ValueError, match="requires panel"):
        ev.evaluate(forecasts, m.mase())


def test_custom_metrics_can_share_a_column_name_with_different_scales(panel, forecasts):
    rows = forecasts.head(1).with_columns(scale=pl.lit(99.0))
    expr = ((pl.col("actual") - pl.col("pred")).abs() / pl.col("scale")).mean()
    metrics = [m.Metric("one", expr, season=1), m.mae(), m.Metric("two", expr, season=2)]

    result = ev.evaluate(rows.lazy(), metrics, by=None, panel=panel).collect()

    assert result.select("one", "mae", "two").row(0) == (1.0, 2.0, 0.5)


def test_quantile_metrics_use_their_own_levels_after_replacement():
    rows = pl.DataFrame({"actual": [10.0], "pred": [8.0], "q0.1": [8.0], "q0.9": [11.0]})
    low = m.pinball().replace(name="low", q=0.1)
    all_levels = m.crps([0.1]).replace(name="all", q=None)

    result = ev.evaluate(rows, [low, all_levels], by=None)

    assert rows.select(low.expr).item() == pytest.approx(0.2)
    assert result.columns == ["low", "all"]
    assert result.row(0) == pytest.approx((0.2, 0.3))
