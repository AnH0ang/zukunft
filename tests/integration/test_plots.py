"""Validate the Vega-Lite data and encodings produced by the plotting API."""

import sys
from datetime import date

import polars as pl
import pytest

import zukunft as zk
from zukunft import plots

pytest.importorskip("altair")


def chart_data(spec):
    return pl.DataFrame(spec["data"]["values"])


@pytest.fixture
def observations():
    """Two interleaved series share one color and differ by 100."""
    return pl.DataFrame(
        {
            "id": ["b", "a"] * 3,
            "time": [3, 3, 1, 1, 2, 2],
            "actual": [103, 3, 101, 1, 102, 2],
            "region": "east",
        }
    )


def test_seasonal_period_restarts_for_each_series(observations):
    chart = plots.seasonal(observations, season=2, by="region")
    data = chart_data(chart.to_dict(validate=True))

    assert data["period"].to_list() == [1, 2, 1, 1, 2, 1]
    assert data["_line"].n_unique() == 4


def test_decomposition_uses_independent_series_trends(observations):
    spec = plots.decomposition(observations, season=3, by="region").to_dict(validate=True)
    trends = chart_data(spec).filter(variable="trend")

    assert trends["value"].sort().to_list() == [1.5, 2.0, 2.5, 101.5, 102.0, 102.5]
    assert spec["encoding"]["row"]["sort"] == ["trend", "seasonal", "remainder"]
    assert spec["resolve"]["scale"]["y"] == "independent"


def test_acf_omits_lags_without_pairs(observations):
    spec = plots.acf(observations, lags=5, by="region").to_dict(validate=True)
    pairs = chart_data(spec).select("lag", "acf").sort("lag")

    assert pairs.rows() == [(1, 0), (1, 0), (2, -0.5), (2, -0.5)]
    assert spec["encoding"]["y"]["scale"]["domain"] == [-1, 1]


def test_single_date_is_a_point_at_midnight():
    frame = pl.DataFrame({"day": [date(2025, 12, 3)], "actual": [17]})
    spec = plots.series(frame).to_dict(validate=True)
    axis = spec["encoding"]["x"]

    assert spec["mark"]["type"] == "point"
    assert chart_data(spec)["_time"].item() == "2025-12-03T00:00:00"
    assert axis["type"] == "temporal"
    assert "%Y" in axis["axis"]["format"]


def test_single_component_values_are_points():
    components = pl.DataFrame(
        {"t": [1], "pred": [3], "actual": [None], "trend": [2], "seasonal": [1]}
    )
    chart = plots.decomposition(components, time="t", keys=[])

    assert chart.to_dict(validate=True)["mark"]["type"] == "point"


@pytest.fixture
def forecast_spec():
    frame = pl.DataFrame(
        {
            "t": [1, 2, 1, 2],
            "model": ["a", "a", "b", "b"],
            "pred": [4, 6, 3, 5],
            "actual": [3, 6, 3, 6],
            "q0.9": 7,
            "q0.5": 5,
            "q0.025": 2,
        }
    )
    return plots.forecast(frame).to_dict(validate=True)


def test_forecast_band_spans_outer_quantiles(forecast_spec):
    band, forecast, _ = forecast_spec["layer"]
    labels = {tip["title"] for tip in forecast["encoding"]["tooltip"]}

    assert band["mark"]["type"] == "area"
    assert band["encoding"]["y"]["stack"] is None
    assert chart_data(forecast_spec).select("_lower", "_upper").rows() == [(2, 7)] * 4
    assert {"Forecast", "Actual", "2.5% quantile", "90% quantile"} <= labels


def test_forecast_shares_model_labels_and_deduplicates_actuals(forecast_spec):
    _, forecast, actual = forecast_spec["layer"]
    encoding = forecast["encoding"]

    assert encoding["color"]["scale"]["domain"] == encoding["shape"]["scale"]["domain"]
    assert actual["mark"]["strokeDash"]
    assert actual["transform"][0]["groupby"] == ["_series", "_time", "actual"]


def test_single_step_forecast_uses_a_rule_per_model():
    frame = pl.DataFrame(
        {"t": 2, "model": ["a", "b"], "pred": [3, 4], "actual": 5, "q0.1": 2, "q0.9": [5, 6]}
    )
    layers = plots.forecast(frame).to_dict(validate=True)["layer"]
    interval, forecast, actual = layers

    assert interval["mark"]["type"] == "rule"
    assert forecast["mark"]["type"] == "point"
    assert actual["mark"]["shape"] == "diamond"
    assert all(layer["encoding"]["x"]["field"] == "_name" for layer in layers)


def test_isolated_actual_is_a_diamond():
    frame = pl.DataFrame({"t": [1, 2, 3], "pred": [3, 5, 6], "actual": [None, 4, None]})
    actual = plots.forecast(frame).to_dict(validate=True)["layer"][-1]

    assert actual["mark"]["point"]["shape"] == "diamond"


def test_paths_only_show_the_selected_series(naive, synthetic):
    fitted = naive.fit(synthetic.train, h=2)
    chart = plots.paths(fitted, samples=3, where=pl.col("id") == 1)
    data = chart_data(chart.to_dict(validate=True))

    assert data["id"].to_list() == [1] * 6
    assert data.group_by("_line").len()["len"].to_list() == [2, 2, 2]


@pytest.fixture
def folds(naive, trend_panel):
    return zk.backtest(naive, trend_panel, zk.splits.expanding(h=2, folds=2))


def test_backtest_draws_each_fold_separately(folds):
    spec = plots.backtest(folds, where=pl.col("id") == 0).to_dict(validate=True)
    forecast, _ = spec["layer"]

    lines = chart_data(spec).group_by("_line").agg("fold")
    assert sorted(lines["fold"].to_list()) == [[0, 0], [1, 1]]
    assert "fold" in {tip["field"] for tip in forecast["encoding"]["tooltip"]}


def test_accuracy_averages_errors_by_step(folds):
    spec = plots.accuracy(folds).to_dict(validate=True)

    # Each step adds the average of the four slopes 1, 2, 3 and 4.
    assert chart_data(spec).sort("step").select("step", "mae").rows() == [(1, 2.5), (2, 5)]


def test_leaderboard_averages_errors_across_steps(folds):
    spec = plots.leaderboard(folds).to_dict(validate=True)

    assert chart_data(spec).select("_name", "mae").rows() == [("last", 3.75)]


@pytest.fixture
def scenarios():
    return pl.DataFrame(
        {
            "t": [1, 2] * 2,
            "model": "price",
            "scenario": ["price_x1"] * 2 + ["price_x2"] * 2,
            "pred": [10, 20, 20, 40],
        }
    )


def test_scenario_lines_keep_each_multiplier_separate(scenarios):
    spec = plots.scenarios(scenarios).to_dict(validate=True)
    lines = chart_data(spec).group_by("_line").agg("pred").sort("_line")

    assert lines["pred"].to_list() == [[10, 20], [20, 40]]


def test_sweep_sums_the_horizon_for_each_multiplier(scenarios):
    spec = plots.sweep(scenarios).to_dict(validate=True)

    assert chart_data(spec).sort("factor").select("factor", "pred").rows() == [(1, 30), (2, 60)]


def test_hierarchy_sums_the_leaves_separately_from_the_total():
    frame = pl.DataFrame(
        {
            "id": [None, 1, 2],
            "t": 1,
            "model": "last",
            "level": ["total", "id", "id"],
            "pred": [5, 2, 3],
        }
    )
    spec = plots.hierarchy(frame).to_dict(validate=True)

    assert chart_data(spec).sort("level").select("level", "pred").rows() == [
        ("id", 5),
        ("total", 5),
    ]


def test_residuals_show_worst_series():
    forecasts = pl.DataFrame(
        {"id": ["A", "B"], "t": 1, "model": "base", "actual": [9, 8], "pred": [7, 8]}
    )
    spec = plots.residuals(forecasts.lazy(), worst=1).to_dict(validate=True)

    assert chart_data(spec).select("id", "residual").rows() == [("A", 2)]


def test_one_step_residuals_connect_across_cutoffs():
    frame = pl.DataFrame(
        {
            "id": "a",
            "t": [1, 2, 3],
            "model": "m",
            "cutoff": [0, 1, 2],
            "step": 1,
            "actual": [3, 5, 8],
            "pred": [2, 3, 5],
        }
    )
    spec = plots.residuals(frame).to_dict(validate=True)

    assert spec["mark"]["type"] == "line"
    assert chart_data(spec)["_line"].n_unique() == 1
    assert spec["encoding"]["y"]["scale"]["zero"]
    assert spec["encoding"]["x"]["axis"]["values"] == [1, 2, 3]


def test_leaderboard_sorts_precomputed_scores():
    scores = pl.DataFrame({"model": ["a", "b"], "mae": [0.2, 0.1]})
    spec = plots.leaderboard(scores).to_dict(validate=True)

    assert chart_data(spec)["mae"].to_list() == [0.2, 0.1]
    assert spec["encoding"]["y"]["sort"] == "x"


def test_calibration_reference_spans_the_unit_square():
    frame = pl.DataFrame({"model": "m", "actual": [2, 3], "q0.5": [2, 2]})
    spec = plots.calibration(frame).to_dict(validate=True)
    reference, observed = spec["layer"]

    assert spec["width"] == spec["height"]
    assert [reference["encoding"][c]["datum"] for c in ("x", "y", "x2", "y2")] == [0, 0, 1, 1]
    assert observed["mark"]["type"] == "point"
    for channel in ("x", "y"):
        axis = observed["encoding"][channel]
        assert axis["scale"]["domain"] == [0, 1]
        assert axis["axis"]["format"].endswith("%")


def test_importance_averages_forecast_steps():
    frame = pl.DataFrame(
        {"step": [1, 2], "feature": "price", "importance": [1, 3], "model": "ridge"}
    )
    spec = plots.importance(frame).to_dict(validate=True)

    assert spec["encoding"]["x"]["scale"]["zero"]
    assert chart_data(spec).select("_label", "importance").rows() == [("ridge · price", 2)]


def test_demand_classes_at_boundaries():
    frame = pl.DataFrame({"adi": [1.32, 1.33, 1.2, 1.4], "cv2": [0.49, 0.1, 0.6, 0.8]})
    vertical, horizontal, points = plots.demand_classes(frame).to_dict(validate=True)["layer"]

    assert vertical["encoding"]["x"]["datum"] == 1.32
    assert horizontal["encoding"]["y"]["datum"] == 0.49
    assert points["encoding"]["shape"]["field"] == points["encoding"]["color"]["field"] == "class"
    assert chart_data(points)["class"].to_list() == ["Smooth", "Intermittent", "Erratic", "Lumpy"]


def test_demand_classes_from_panel_history(demand):
    points = plots.demand_classes(demand).to_dict(validate=True)["layer"][-1]

    assert chart_data(points).sort("id").select("id", "class").rows() == [
        ("a", "Intermittent"),
        ("b", "Smooth"),
    ]


def test_demand_classes_do_not_expand_single_point_range():
    frame = pl.DataFrame({"adi": [1.32], "cv2": [0.49]})
    spec = plots.demand_classes(frame).to_dict(validate=True)

    assert len(spec["layer"]) == 1


def test_undefined_demand_class_has_no_legend():
    frame = pl.DataFrame({"adi": [None], "cv2": [None]})
    points = plots.demand_classes(frame).to_dict(validate=True)["layer"][0]

    assert points["encoding"]["color"]["legend"] is None


def test_complete_panel_has_no_gaps(trend_panel):
    spec = plots.gaps(trend_panel).to_dict(validate=True)

    assert chart_data(spec)["gaps"].to_list() == [0] * 4
    assert "No missing time steps" in spec["title"]["subtitle"]


def test_default_detector_finds_a_single_spike(trend_panel):
    spike = (pl.col("id") == 1) & (pl.col("t") == 7)
    frame = trend_panel.frame.with_columns(y=pl.when(spike).then(999).otherwise("y"))

    spec = plots.outliers(trend_panel.replace(frame=frame)).to_dict(validate=True)

    flagged = chart_data(spec).filter("is_outlier")
    assert flagged.select("id", "t", "actual").rows() == [(1, 7, 999)]


def test_outlier_annotation_shares_series_axes_and_shows_limits():
    frame = pl.DataFrame(
        {"t": [0, 1], "actual": [0, 15], "is_outlier": [False, True], "lower": -5, "upper": 5}
    )
    curve, dots = plots.outliers(frame).to_dict(validate=True)["layer"]

    assert dots["encoding"]["x"] == curve["encoding"]["x"]
    assert dots["encoding"]["y"] == curve["encoding"]["y"]
    assert {tip["field"] for tip in dots["encoding"]["tooltip"]} >= {"actual", "lower", "upper"}


@pytest.mark.parametrize(
    "plot,options,message",
    [
        (plots.series, {"where": pl.col("id") == 5}, "No rows selected"),
        (plots.series, {"n": 0}, "n must be positive"),
        (plots.seasonal, {"season": 0}, "season must be positive"),
        (plots.decomposition, {}, "Provide season"),
        (plots.acf, {"lags": -1}, "lags must be positive"),
        (plots.paths, {}, "sample"),
        (plots.calibration, {}, "quantiles"),
        (plots.sweep, {}, "scenarios.sweep"),
    ],
    ids=["empty", "limit", "season", "decomposition", "lags", "paths", "calibration", "sweep"],
)
def test_invalid_plot_inputs(plot, options, message):
    frame = pl.DataFrame({"id": [0], "day": 1, "model": "x", "scenario": "base", "pred": 1.0})

    with pytest.raises(ValueError, match=message):
        plot(frame, **options)


@pytest.mark.parametrize("data", [[1, 2, 3], {"y": [1, 2, 3]}], ids=["list", "mapping"])
def test_series_requires_polars(data):
    with pytest.raises(TypeError, match="Polars frame"):
        plots.series(data)


def test_missing_altair_suggests_plots_extra(monkeypatch, synthetic):
    monkeypatch.setitem(sys.modules, "altair", None)

    with pytest.raises(ImportError, match=r"zukunft\[plots\]"):
        plots.series(synthetic.panel)
