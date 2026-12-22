"""StatsForecast 2.1.1 MFLES components and temporal model selection."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from zukunft import models

DATA = Path(__file__).with_name("data")


def cases_for(name: str) -> pl.DataFrame:
    histories = (
        pl.read_parquet(DATA / "advanced.parquet")
        .select("series", "season", "h", "y", "target")
        .unique("series")
    )
    return (
        pl.read_parquet(DATA / "mfles.parquet")
        .filter(model=name)
        .join(histories, on="series", validate="1:1")
        .sort("series")
    )


def test_mfles_components() -> None:
    for (period,), group in cases_for("MFLES").group_by("season", maintain_order=True):
        model = models.MFLES(season=period)
        history = group.select("series", "y").explode("y").with_row_index("t")
        future = group.select("series", pl.int_ranges(pl.col("h")).alias("t")).explode("t")
        state = model.fit_frame(history, ["series"], "t", "y")

        forecast = model.predict_frame(state, future, ["series"], "t")
        parts = model.predict_frame(state, future, ["series"], "t", components=True)

        np.testing.assert_allclose(forecast["pred"], group["pred"].explode(), rtol=1e-3)
        np.testing.assert_allclose(parts["seasonal"], group["seasonal"].explode(), rtol=1e-3)
        np.testing.assert_allclose(parts["trend"], group["trend"].explode(), rtol=1e-3)


def test_automfles_model_selection() -> None:
    choices = []
    for (period, h), group in cases_for("AutoMFLES").group_by("season", "h", maintain_order=True):
        model = models.AutoMFLES(season=period, test_size=h)
        history = group.select("series", "y").explode("y").with_row_index("t")

        state = model.fit_frame(history, ["series"], "t", "y")

        assert state["series"].equals(group["series"])
        matches = state["selected"] == group["selected"]
        choices.extend(matches)
        # A different choice must have a better validation score.
        for params, score in zip(
            state.filter(~matches)["params"], group.filter(~matches)["score"], strict=True
        ):
            assert params[0] <= score
    assert np.mean(choices) >= 0.95


def test_automfles_competition_forecasts() -> None:
    cases = cases_for("AutoMFLES").filter(pl.col("target").is_not_null())
    for case in cases.iter_rows(named=True):
        model = models.AutoMFLES(season=case["season"], test_size=case["h"])
        history = pl.DataFrame({"id": 1, "t": range(len(case["y"])), "y": case["y"]})
        future = pl.DataFrame({"id": 1, "t": range(case["h"])})
        state = model.fit_frame(history, ["id"], "t", "y")

        forecast = model.predict_frame(state, future, ["id"], "t")

        np.testing.assert_allclose(
            forecast["pred"], case["pred"], rtol=1e-3, err_msg=case["series"]
        )


def test_automfles_rejects_empty_holdout() -> None:
    with pytest.raises(ValueError, match="test_size"):
        models.AutoMFLES(test_size=0)


def test_automfles_update_preserves_search_and_prediction_horizon() -> None:
    model = models.AutoMFLES(season=[4, 7], test_size=3)
    t = np.arange(60)
    history = pl.DataFrame({"id": "a", "t": t, "y": 2 + np.sin(t) + t % 4})
    initial = model.fit_frame(history.head(50), ["id"], "t", "y")
    updated = model.update_frame(initial, history, ["id"], "t", "y")
    assert updated.select("selected", "params").equals(initial.select("selected", "params"))
    assert len(updated["fitted"][0]) == len(history)
    future = pl.DataFrame({"id": "a", "t": np.arange(60, 71)})
    forecast = model.predict_frame(updated, future, ["id"], "t")
    parts = model.predict_frame(updated, future, ["id"], "t", components=True)
    assert len(forecast) == 11
    np.testing.assert_allclose(
        forecast["pred"], parts["trend"] + parts["seasonal"], rtol=1e-12, atol=0
    )
