from math import sqrt

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import Panel, metrics
from zukunft.evaluation import combine, evaluate, override, weights, with_actual


@pytest.fixture
def history():
    data = pl.DataFrame({"id": [1] * 4, "t": range(4), "y": [0.0, 1.0, 4.0, 10.0]})
    return Panel(data, keys="id", time="t", target="y", freq="1i")


@pytest.fixture
def forecasts():
    """Model a undershoots by two and model b overshoots by four."""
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


def test_inverse_mae_weights_cancel_opposite_errors(forecasts):
    model_weights = weights(forecasts, metrics.mae())

    result = combine(forecasts, model_weights)

    assert_frame_equal(model_weights, pl.DataFrame({"model": ["a", "b"], "weight": [2 / 3, 1 / 3]}))
    assert result.select("pred", "q0.5").row(0) == pytest.approx((10.0, 10.0))


def test_override_appends_one_point_forecast(forecasts):
    manual = pl.DataFrame({"t": [3], "pred": [11.0]})

    result = override(forecasts, manual)

    assert_frame_equal(result.head(2), forecasts)
    assert result.height == 3
    assert result.select("model", "pred", "q0.5").row(2) == ("override", 11.0, None)


@pytest.mark.parametrize(
    "indices, expected",
    [
        pytest.param([2, 1, 2], [6.0, 4.0, 6.0], id="repeated-nanoseconds"),
        pytest.param([0, 3], [2.0, 8.0], id="null-time"),
    ],
)
def test_with_actual_preserves_forecast_order_and_precision(indices, expected):
    time = pl.Series("time", [None, 42, 43, 61], dtype=pl.Datetime("ns"))
    data = pl.DataFrame({"id": [1] * 4, "time": time, "y": [2, 4, 6, 8]})
    panel = Panel(data, keys="id", time="time", target="y", freq="1ns")
    grid = data.select("id", "time")[indices]

    result = with_actual(grid, panel)

    assert_frame_equal(result, grid.with_columns(pl.Series("actual", expected)))


def test_renamed_metrics_keep_their_formula_and_season(history, forecasts):
    scores = [
        metrics.rmsse().replace(name="daily"),
        metrics.rmsse().replace(name="two_days", season=2),
        metrics.mase().replace(name="rmsse"),
    ]

    result = evaluate(forecasts, scores, panel=history)

    # Daily differences are 1 and 3. The only two-day difference is 4.
    expected = pl.DataFrame(
        {
            "model": ["a", "b"],
            "daily": [2 / sqrt(5), 4 / sqrt(5)],
            "two_days": [0.5, 1.0],
            "rmsse": [1.0, 2.0],
        }
    )
    assert_frame_equal(result, expected)


def test_each_skill_score_uses_its_own_benchmark(forecasts):
    scores = [metrics.skill(model).replace(name=f"vs_{model}") for model in ("a", "b")]

    result = evaluate(forecasts, scores)

    expected = pl.DataFrame({"model": ["a", "b"], "vs_a": [0.0, -1.0], "vs_b": [0.5, 0.0]})
    assert_frame_equal(result, expected)


def test_metric_inputs_do_not_overwrite_existing_columns(forecasts):
    rows = forecasts.with_columns(_zk_pinball=pl.lit(42.0), _benchmark=pl.lit(30.0))
    scores = [
        metrics.pinball(),
        metrics.skill("a"),
        pl.col("_zk_pinball").first(),
        metrics.skill("a").replace(name="ref", expr=pl.col("_benchmark").first()),
        metrics.Metric("inferred", pl.col("_zk_pinball").mean(), infer_quantiles=True),
    ]

    result = evaluate(rows, scores)

    expected = pl.DataFrame(
        {
            "model": ["a", "b"],
            "pinball": [1.0, 2.0],
            "skill": [0.0, -1.0],
            "_zk_pinball": [42.0, 42.0],
            "ref": [8.0, 8.0],
            "inferred": [1.0, 2.0],
        }
    )
    assert_frame_equal(result, expected)


def test_scaled_metric_requires_history(forecasts):
    with pytest.raises(ValueError, match="requires panel"):
        evaluate(forecasts, metrics.mase())


def test_custom_metrics_can_share_a_scale_column(history, forecasts):
    rows = forecasts.head(1).with_columns(scale=pl.lit(99.0))
    error = (pl.col("actual") - pl.col("pred")).abs()
    scaled = (error / pl.col("scale")).mean()
    scores = [
        metrics.Metric("one", scaled, season=1),
        metrics.mae(),
        metrics.Metric("two", scaled, season=2),
    ]

    result = evaluate(rows.lazy(), scores, by=None, panel=history).collect()

    assert_frame_equal(result, pl.DataFrame({"one": [1.0], "mae": [2.0], "two": [0.5]}))


def test_replacing_quantiles_updates_expressions_and_scores():
    rows = pl.DataFrame({"actual": [10.0], "pred": [8.0], "q0.1": [8.0], "q0.9": [11.0]})
    low = metrics.pinball().replace(name="low", q=0.1)
    all_levels = metrics.crps([0.1]).replace(name="all", q=None)

    result = evaluate(rows, [low, all_levels], by=None)

    assert rows.select(low.expr).item() == pytest.approx(0.2)
    assert_frame_equal(result, pl.DataFrame({"low": [0.2], "all": [0.3]}))
