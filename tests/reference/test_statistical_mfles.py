"""StatsForecast 2.1.1 MFLES components and temporal model selection."""

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from zukunft import models

DATA = Path(__file__).with_name("data")


@pytest.mark.parametrize("name", ["MFLES", "AutoMFLES"])
def test_mfles_reference(name: str) -> None:
    histories = (
        pl.read_parquet(DATA / "advanced.parquet")
        .select("series", "season", "h", "y", "target")
        .unique("series")
    )
    cases = (
        pl.read_parquet(DATA / "mfles.parquet")
        .filter(pl.col("model") == name)
        .join(histories, on="series", validate="1:1")
    )
    assert cases.height == 70
    choices = []
    accuracy = {"m3": [], "m4": []}
    for (period, h), group in cases.group_by("season", "h"):
        group = group.sort("series")
        model = (
            models.AutoMFLES(season=period, test_size=h)
            if name == "AutoMFLES"
            else models.MFLES(season=period)
        )
        history = (
            group.select("series", "y")
            .explode("y")
            .with_columns(t=pl.int_range(pl.len()).over("series"))
        )
        future = group.select("series", pl.int_ranges(pl.col("h")).alias("t")).explode("t")
        state = model.fit_frame(history, ["series"], "t", "y")
        forecast = model.predict_frame(state, future, ["series"], "t")
        if name == "MFLES":
            parts = model.predict_frame(state, future, ["series"], "t", components=True)
            for column in ["pred", "seasonal", "trend"]:
                result = forecast if column == "pred" else parts
                np.testing.assert_allclose(
                    result[column],
                    group[column].explode(),
                    rtol=1e-3,
                    atol=0,
                    err_msg=f"{period=} {h=} {column}",
                )
            continue
        forecasts = forecast.group_by("series", maintain_order=True).agg("pred")
        for row, fit, pred in zip(
            group.to_dicts(), state.to_dicts(), forecasts.to_dicts(), strict=True
        ):
            key = row["series"]
            assert key == fit["series"] == pred["series"]
            matched = fit["selected"] == row["selected"]
            choices.append(matched)
            if row["score"] is None:
                # Fewer than four observations would remain after a holdout.
                assert fit["params"] == []
            else:
                assert len(fit["params"]) == 1
                assert np.isfinite(fit["params"][0])
            if not matched:
                # AutoMFLES uses validation sMAPE instead of an information criterion.
                assert row["score"] is not None
                assert fit["params"][0] <= row["score"], key
            if row["target"] is not None:
                y = np.asarray(row["y"])
                scale = np.abs(y[period:] - y[:-period]).mean()
                target = np.asarray(row["target"])
                accuracy[key[:2]].append(
                    (
                        np.abs(target - pred["pred"]).mean() / scale,
                        np.abs(target - row["pred"]).mean() / scale,
                    )
                )
    if name == "AutoMFLES":
        assert np.mean(choices) >= 0.95
        for dataset, scores in accuracy.items():
            assert scores
            actual, reference = np.mean(scores, axis=0)
            assert actual == pytest.approx(reference, rel=0.01, abs=0), dataset


def test_automfles_update_preserves_search_and_prediction_horizon() -> None:
    with pytest.raises(ValueError, match="test_size"):
        models.AutoMFLES(test_size=0)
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
