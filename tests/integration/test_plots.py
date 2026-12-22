"""Check chart data, encodings and invalid inputs."""

import sys
from datetime import date

import polars as pl
import pytest

import zukunft as zk
from zukunft import plots

pytest.importorskip("altair")


def test_paths_only_show_the_selected_series(naive_forecaster):
    panel = zk.datasets.synthetic(2, length=20, h=2).train
    fit = naive_forecaster.fit(panel, 2)

    chart = plots.paths(fit, samples=3, where=pl.col("id") == 1).to_dict(validate=True)

    records = chart["data"]["values"]
    assert len(records) == 6
    assert {row["id"] for row in records} == {1}
    assert len({row["_line"] for row in records}) == 3


def test_residuals_show_the_worst_series():
    forecasts = pl.DataFrame(
        {"id": ["A", "B"], "t": [1, 1], "model": "base", "actual": [9, 8], "pred": [7, 8]}
    )

    chart = plots.residuals(forecasts.lazy(), worst=1).to_dict(validate=True)

    rows = chart["data"]["values"]
    assert [(row["id"], row["residual"]) for row in rows] == [("A", 2)]


def test_precomputed_leaderboard():
    scores = pl.DataFrame({"model": ["a", "b"], "mae": [0.2, 0.1]})
    chart = plots.leaderboard(scores).to_dict(validate=True)
    assert [row["mae"] for row in chart["data"]["values"]] == [0.2, 0.1]
    assert chart["encoding"]["y"]["sort"] == "x"


@pytest.mark.parametrize(
    "plot, options, message",
    [
        pytest.param(
            plots.series, {"where": pl.col("id") == 5}, "No rows selected", id="empty-selection"
        ),
        pytest.param(plots.series, {"n": 0}, "n must be positive", id="zero-series"),
        pytest.param(plots.seasonal, {"season": 0}, "season must be positive", id="zero-season"),
        pytest.param(plots.decomposition, {}, "Provide season", id="missing-season"),
        pytest.param(plots.acf, {"lags": -1}, "lags must be positive", id="negative-lags"),
        pytest.param(plots.paths, {}, "sample", id="missing-samples"),
        pytest.param(plots.calibration, {}, "quantiles", id="missing-quantiles"),
        pytest.param(plots.sweep, {}, "scenarios.sweep", id="missing-multiplier"),
    ],
)
def test_invalid_plot_inputs(plot, options, message):
    data = pl.DataFrame(
        {"id": [0], "day": [1], "model": ["x"], "scenario": ["base"], "pred": [1.0]}
    )
    with pytest.raises(ValueError, match=message):
        plot(data, **options)


def test_series_rejects_plain_lists():
    with pytest.raises(TypeError, match="Polars frame"):
        plots.series([1, 2, 3])


def test_series_requires_altair(single_series, monkeypatch):
    monkeypatch.setitem(sys.modules, "altair", None)
    with pytest.raises(ImportError, match=r"zukunft\[plots\]"):
        plots.series(single_series.panel)


def test_single_date_keeps_the_calendar_day_and_a_visible_point():
    df = pl.DataFrame({"day": [date(2025, 12, 3)], "actual": [17]})
    spec = plots.series(df).to_dict(validate=True)
    assert spec["mark"]["type"] == "point"
    assert spec["data"]["values"][0]["_time"] == "2025-12-03T00:00:00"
    assert spec["encoding"]["x"]["type"] == "temporal"
    assert "%Y" in spec["encoding"]["x"]["axis"]["format"]


@pytest.fixture
def forecasts():
    return pl.DataFrame(
        {
            "t": [1, 2, 1, 2],
            "model": ["a", "a", "b", "b"],
            "pred": [4, 6, 3, 5],
            "actual": [3, 6, 3, 6],
            "q0.9": [7] * 4,
            "q0.5": [5] * 4,
            "q0.025": [2] * 4,
        }
    )


def test_forecast_layers_explain_outer_quantiles_and_deduplicate_actuals(forecasts):
    spec = plots.forecast(forecasts).to_dict(validate=True)

    band, forecast, actual = spec["layer"]
    assert band["mark"]["type"] == "area"
    assert band["encoding"]["y"]["stack"] is None
    assert {row["_lower"] for row in spec["data"]["values"]} == {2}
    assert {row["_upper"] for row in spec["data"]["values"]} == {7}
    labels = [tip["title"] for tip in forecast["encoding"]["tooltip"]]
    assert {"Forecast", "Actual", "2.5% quantile", "90% quantile"} <= set(labels)
    assert (
        forecast["encoding"]["color"]["scale"]["domain"]
        == forecast["encoding"]["shape"]["scale"]["domain"]
    )
    assert actual["mark"]["strokeDash"]
    assert actual["transform"][0]["groupby"] == ["_series", "_time", "actual"]


@pytest.mark.parametrize("plot, group", [(plots.backtest, "fold"), (plots.scenarios, "scenario")])
def test_forecast_lines_stay_separate_within_one_model(forecasts, plot, group):
    data = forecasts.with_columns(pl.col("model").alias(group), model=pl.lit("naive"))

    spec = plot(data).to_dict(validate=True)

    rows = spec["data"]["values"]
    lines = pl.DataFrame(rows).group_by("_line").agg(group)
    assert sorted(lines[group].to_list()) == [["a", "a"], ["b", "b"]]


def test_single_step_forecasts_show_intervals_and_actuals_per_model():
    data = pl.DataFrame(
        {
            "t": [2, 2],
            "model": ["a", "b"],
            "pred": [3, 4],
            "actual": [5, 5],
            "q0.1": [2, 2],
            "q0.9": [5, 6],
        }
    )
    interval, forecast, actual = plots.forecast(data).to_dict(validate=True)["layer"]
    assert interval["mark"]["type"] == "rule"
    assert forecast["mark"]["type"] == "point"
    assert actual["mark"]["shape"] == "diamond"
    assert all(layer["encoding"]["x"]["field"] == "_name" for layer in (interval, forecast, actual))


def test_one_step_residuals_follow_time_across_cutoffs():
    data = pl.DataFrame(
        {
            "id": ["a"] * 3,
            "t": [1, 2, 3],
            "model": ["m"] * 3,
            "cutoff": [0, 1, 2],
            "step": [1] * 3,
            "actual": [3, 5, 8],
            "pred": [2, 3, 5],
        }
    )
    spec = plots.residuals(data).to_dict(validate=True)
    assert spec["mark"]["type"] == "line"
    assert len({row["_line"] for row in spec["data"]["values"]}) == 1
    assert spec["encoding"]["y"]["scale"]["zero"]
    assert spec["encoding"]["x"]["axis"]["values"] == [1, 2, 3]


def test_isolated_observation_has_a_visible_marker():
    df = pl.DataFrame({"t": [1, 2, 3], "pred": [3, 5, 6], "actual": [None, 4, None]})
    actual = plots.forecast(df).to_dict(validate=True)["layer"][-1]
    assert actual["mark"]["point"]["shape"] == "diamond"


def test_single_step_decomposition_has_visible_markers():
    components = pl.DataFrame(
        {"t": [1], "pred": [3], "actual": [None], "trend": [2], "seasonal": [1]}
    )
    spec = plots.decomposition(components, time="t", keys=[]).to_dict(validate=True)
    assert spec["mark"]["type"] == "point"


@pytest.fixture
def regional_series():
    return pl.DataFrame(
        {
            "id": ["b", "a"] * 3,
            "time": [3, 3, 1, 1, 2, 2],
            "actual": [103, 3, 101, 1, 102, 2],
            "region": ["east"] * 6,
        }
    )


def test_seasonal_periods_restart_for_each_series_in_a_region(regional_series):
    seasonal = plots.seasonal(regional_series, season=2, by="region").to_dict(validate=True)

    rows = seasonal["data"]["values"]
    assert [row["period"] for row in rows] == [1, 2, 1, 1, 2, 1]
    assert len({row["_line"] for row in rows}) == 4


def test_decomposition_keeps_trends_separate_within_a_region(regional_series):
    parts = plots.decomposition(regional_series, season=3, by="region").to_dict(validate=True)

    assert parts["encoding"]["row"]["sort"] == ["trend", "seasonal", "remainder"]
    assert parts["resolve"]["scale"]["y"] == "independent"
    trends = [row["value"] for row in parts["data"]["values"] if row["variable"] == "trend"]
    assert sorted(trends) == [1.5, 2.0, 2.5, 101.5, 102.0, 102.5]


def test_acf_respects_series_boundaries_within_a_region(regional_series):
    acf = plots.acf(regional_series, lags=5, by="region").to_dict(validate=True)

    assert acf["encoding"]["y"]["scale"]["domain"] == [-1, 1]
    assert sorted((r["lag"], r["acf"]) for r in acf["data"]["values"]) == [
        (1, 0),
        (1, 0),
        (2, -0.5),
        (2, -0.5),
    ]


def test_calibration_reference_covers_unit_square_with_one_quantile():
    frame = pl.DataFrame({"model": ["m", "m"], "actual": [2, 3], "q0.5": [2, 2]})
    spec = plots.calibration(frame).to_dict(validate=True)
    assert spec["width"] == spec["height"]
    reference, observed = spec["layer"]
    assert [reference["encoding"][c]["datum"] for c in ("x", "y", "x2", "y2")] == [0, 0, 1, 1]
    assert observed["mark"]["type"] == "point"
    for channel in ("x", "y"):
        assert observed["encoding"][channel]["scale"]["domain"] == [0, 1]
        assert observed["encoding"][channel]["axis"]["format"].endswith("%")


def test_importance_averages_forecast_steps_in_fitted_column_order():
    frame = pl.DataFrame(
        {
            "step": [1, 2],
            "feature": ["price"] * 2,
            "importance": [1, 3],
            "model": ["ridge"] * 2,
        }
    )
    spec = plots.importance(frame).to_dict(validate=True)
    assert spec["encoding"]["x"]["scale"]["zero"]
    assert [(r["_label"], r["importance"]) for r in spec["data"]["values"]] == [
        ("ridge · price", 2)
    ]


def test_demand_classes_identify_boundaries():
    data = pl.DataFrame({"adi": [1.32, 1.33, 1.2, 1.4], "cv2": [0.49, 0.1, 0.6, 0.8]})
    x, y, points = plots.demand_classes(data).to_dict(validate=True)["layer"]
    assert x["encoding"]["x"]["datum"] == 1.32
    assert y["encoding"]["y"]["datum"] == 0.49
    assert points["encoding"]["shape"]["field"] == points["encoding"]["color"]["field"] == "class"
    assert [r["class"] for r in points["data"]["values"]] == [
        "Smooth",
        "Intermittent",
        "Erratic",
        "Lumpy",
    ]


def test_demand_classes_omit_boundaries_outside_the_data_range():
    data = pl.DataFrame({"adi": [1.32], "cv2": [0.49]})
    assert len(plots.demand_classes(data).to_dict()["layer"]) == 1


def test_demand_classes_hide_legend_when_all_values_are_missing():
    data = pl.DataFrame({"adi": [None], "cv2": [None]})
    spec = plots.demand_classes(data).to_dict()
    assert spec["layer"][0]["encoding"]["color"]["legend"] is None


def test_outlier_annotation_uses_the_series_axes_and_shows_detector_limits():
    data = pl.DataFrame(
        {
            "t": [0, 1],
            "actual": [0, 15],
            "is_outlier": [False, True],
            "lower": [-5, -5],
            "upper": [5, 5],
        }
    )
    spec = plots.outliers(data).to_dict(validate=True)
    curve, dots = spec["layer"]
    assert dots["encoding"]["x"] == curve["encoding"]["x"]
    assert dots["encoding"]["y"] == curve["encoding"]["y"]
    assert {tip["field"] for tip in dots["encoding"]["tooltip"]} >= {"actual", "lower", "upper"}
