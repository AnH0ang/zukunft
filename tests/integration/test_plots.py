"""Validate all charts against the Vega-Lite schema."""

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
