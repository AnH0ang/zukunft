"""Validate all charts against the Vega-Lite schema."""

from datetime import date

import polars as pl
import pytest

import zukunft as zk

alt = pytest.importorskip("altair")


@pytest.mark.parametrize("name", zk.plots.__all__)
def test_plot(name):
    p = zk.Panel(
        pl.DataFrame(
            {"id": ["B"] * 10 + ["A"] * 10, "day": list(range(10)) * 2, "y": list(range(10)) * 2}
        ),
        keys="id",
        target="y",
        freq="1i",
        time="day",
    )
    bt = pl.DataFrame(
        {
            "id": ["B", "B", "A", "A"],
            "day": [8, 9, 8, 9],
            "model": ["base"] * 4,
            "cutoff": [7] * 4,
            "step": [1, 2, 1, 2],
            "pred": [8.0, 8.0, 8.0, 7.0],
            "q0.1": [7.0] * 4,
            "q0.9": [10.0] * 4,
            "actual": [8.0, 9.0, 8.0, 9.0],
            "fold": [1] * 4,
        }
    )
    args = {}
    if name in ("series", "seasonal", "decomposition", "demand_classes", "gaps", "outliers", "acf"):
        data = p
        if name in ("seasonal", "decomposition"):
            args["season"] = 3
    elif name == "importance":
        data = pl.DataFrame({"model": ["rf"], "feature": ["x"], "importance": [1.0]})
    elif name == "hierarchy":
        data = bt.with_columns(level=pl.lit("city"))
    elif name == "paths":
        data = bt.with_columns(sample=pl.lit(1))
    elif name in ("scenarios", "sweep"):
        data = bt.with_columns(scenario=pl.lit("price_x0.9"))
    else:
        data = bt.lazy()
        args.update(n=1, worst=zk.metrics.mae())
    spec = getattr(zk.plots, name)(data, **args).to_dict(validate=True)
    assert "$schema" in spec
    assert "mark" in spec or "layer" in spec


def test_fitted_paths_and_worst_forecasts():
    panel = zk.datasets.synthetic(2, length=20, h=2).train
    fit = zk.Forecaster({"base": zk.models.Naive()}).fit(panel, 2)
    paths = zk.plots.paths(fit, samples=3, where=pl.col("id") == 1).to_dict(validate=True)
    records = paths["data"]["values"]
    assert len(records) == 6
    assert {row["id"] for row in records} == {1}
    assert len({row["_line"] for row in records}) == 3

    pred = fit.predict().with_columns(actual=pl.col("pred") + pl.col("id"))
    chart = zk.plots.residuals(pred.lazy(), worst=1).to_dict(validate=True)
    rows = chart["data"]["values"]
    assert [row["id"] for row in rows] == [1, 1]
    assert [row["residual"] for row in rows] == pytest.approx([1.0, 1.0])


def test_precomputed_leaderboard():
    scores = pl.DataFrame({"model": ["a", "b"], "mae": [0.2, 0.1]})
    chart = zk.plots.leaderboard(scores).to_dict(validate=True)
    assert [row["mae"] for row in chart["data"]["values"]] == [0.2, 0.1]
    assert chart["encoding"]["y"]["sort"] == "x"


@pytest.mark.parametrize(
    "plot,options,message",
    [
        ("series", {"where": pl.col("id") == 5}, "No rows selected"),
        ("series", {"n": 0}, "n must be positive"),
        ("seasonal", {"season": 0}, "season must be positive"),
        ("decomposition", {}, "Provide season"),
        ("acf", {"lags": -1}, "lags must be positive"),
        ("paths", {}, "sample"),
        ("calibration", {}, "quantiles"),
        ("sweep", {}, "scenarios.sweep"),
    ],
)
def test_invalid_plot_inputs(plot, options, message):
    data = pl.DataFrame(
        {"id": [0], "day": [1], "model": ["x"], "scenario": ["base"], "pred": [1.0]}
    )
    with pytest.raises(ValueError, match=message):
        getattr(zk.plots, plot)(data, **options)


def test_plot_dependencies_and_type(monkeypatch):
    import sys

    with pytest.raises(TypeError, match="Polars frame"):
        zk.plots.series([1, 2, 3])
    monkeypatch.setitem(sys.modules, "altair", None)
    with pytest.raises(ImportError, match=r"zukunft\[plots\]"):
        zk.plots.series(zk.datasets.air_passengers().panel)


def test_single_date_keeps_the_calendar_day_and_a_visible_point():
    df = pl.DataFrame({"day": [date(2025, 12, 3)], "actual": [17]})
    spec = zk.plots.series(df).to_dict(validate=True)
    assert spec["mark"]["type"] == "point"
    assert spec["data"]["values"][0]["_time"] == "2025-12-03T00:00:00"
    assert spec["encoding"]["x"]["type"] == "temporal"
    assert "%Y" in spec["encoding"]["x"]["axis"]["format"]


def test_forecast_layers_explain_outer_quantiles_and_deduplicate_actuals():
    frame = pl.DataFrame(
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
    spec = zk.plots.forecast(frame).to_dict(validate=True)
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
    interval, forecast, actual = zk.plots.forecast(data).to_dict(validate=True)["layer"]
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
    spec = zk.plots.residuals(data).to_dict(validate=True)
    assert spec["mark"]["type"] == "line"
    assert len({row["_line"] for row in spec["data"]["values"]}) == 1
    assert spec["encoding"]["y"]["scale"]["zero"]
    assert spec["encoding"]["x"]["axis"]["values"] == [1, 2, 3]


def test_isolated_observations_and_components_have_visible_markers():
    df = pl.DataFrame({"t": [1, 2, 3], "pred": [3, 5, 6], "actual": [None, 4, None]})
    actual = zk.plots.forecast(df).to_dict(validate=True)["layer"][-1]
    assert actual["mark"]["point"]["shape"] == "diamond"

    components = df.head(1).with_columns(trend=pl.lit(2), seasonal=pl.lit(1))
    spec = zk.plots.decomposition(components, time="t", keys=[]).to_dict(validate=True)
    assert spec["mark"]["type"] == "point"


def test_observation_plots_keep_series_separate_with_a_shared_color():
    df = pl.DataFrame(
        {
            "id": ["b", "a"] * 3,
            "time": [3, 3, 1, 1, 2, 2],
            "actual": [103, 3, 101, 1, 102, 2],
            "region": ["east"] * 6,
        }
    )
    seasonal = zk.plots.seasonal(df, season=2, by="region").to_dict(validate=True)
    rows = seasonal["data"]["values"]
    assert [row["period"] for row in rows] == [1, 2, 1, 1, 2, 1]
    assert len({row["_line"] for row in rows}) == 4

    parts = zk.plots.decomposition(df, season=3, by="region").to_dict(validate=True)
    assert parts["encoding"]["row"]["sort"] == ["trend", "seasonal", "remainder"]
    assert parts["resolve"]["scale"]["y"] == "independent"
    trends = [row["value"] for row in parts["data"]["values"] if row["variable"] == "trend"]
    assert sorted(trends) == [1.5, 2.0, 2.5, 101.5, 102.0, 102.5]

    acf = zk.plots.acf(df, lags=5, by="region").to_dict(validate=True)
    assert acf["encoding"]["y"]["scale"]["domain"] == [-1, 1]
    assert sorted((r["lag"], r["acf"]) for r in acf["data"]["values"]) == [
        (1, 0),
        (1, 0),
        (2, -0.5),
        (2, -0.5),
    ]


def test_calibration_reference_covers_unit_square_with_one_quantile():
    frame = pl.DataFrame({"model": ["m", "m"], "actual": [2, 3], "q0.5": [2, 2]})
    spec = zk.plots.calibration(frame).to_dict(validate=True)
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
    spec = zk.plots.importance(frame).to_dict(validate=True)
    assert spec["encoding"]["x"]["scale"]["zero"]
    assert [(r["_label"], r["importance"]) for r in spec["data"]["values"]] == [
        ("ridge · price", 2)
    ]


def test_demand_classes_identify_boundaries_without_expanding_tight_ranges():
    data = pl.DataFrame({"adi": [1.32, 1.33, 1.2, 1.4], "cv2": [0.49, 0.1, 0.6, 0.8]})
    x, y, points = zk.plots.demand_classes(data).to_dict(validate=True)["layer"]
    assert x["encoding"]["x"]["datum"] == 1.32
    assert y["encoding"]["y"]["datum"] == 0.49
    assert points["encoding"]["shape"]["field"] == points["encoding"]["color"]["field"] == "class"
    assert [r["class"] for r in points["data"]["values"]] == [
        "Smooth",
        "Intermittent",
        "Erratic",
        "Lumpy",
    ]
    assert len(zk.plots.demand_classes(data.head(1)).to_dict()["layer"]) == 1
    undefined = zk.plots.demand_classes(pl.DataFrame({"adi": [None], "cv2": [None]})).to_dict()
    assert undefined["layer"][0]["encoding"]["color"]["legend"] is None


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
    spec = zk.plots.outliers(data).to_dict(validate=True)
    curve, dots = spec["layer"]
    assert dots["encoding"]["x"] == curve["encoding"]["x"]
    assert dots["encoding"]["y"] == curve["encoding"]["y"]
    assert {tip["field"] for tip in dots["encoding"]["tooltip"]} >= {"actual", "lower", "upper"}
