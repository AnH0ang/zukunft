"""StatsForecast 2.1.1 MFLES components and temporal model selection."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from zukunft import models

# Forecast rows contain the mean, trend and seasonal component on the original scale.
# fmt: off
MFLES = {
    "short": {
        "values": [2, 1, 3, 7, 6],
        "components": [
            [2.5157074, 5.9512247, -3.4355173],
            [7.061615, 7.061615, 0],
            [15.417129, 8.379184, 7.0379446],
            [11.480711, 9.9425875, 1.5381235],
            [22.759334, 19.710162, 3.0491723],
        ],
        "selection": "weighted=1,smooth=1,ma=default,seasonal=1",
        "scores": [],
        "automatic": [2.5320339, 7.2946935, 16.345613, 12.848543, 28.548795],
    },
    "intermittent": {
        "values": [0, 0, 4, 0, 2, 0, 0, 7, 0, 1],
        "components": [
            [2.0626505, -0.24484626, 2.3074967],
            [3.5003019, -0.24469534, 3.7449972],
            [0.72961911, -0.24454441, 0.97416352],
            [0.33393736, -0.24439349, 0.57833085],
            [0.33454106, -0.24378979, 0.57833085],
        ],
        "selection": "weighted=1,smooth=1,ma=default,seasonal=1",
        "scores": [],
        "automatic": [1.4797756, 4.4797756, 0.87977558, 0.72977558, 0.72977558],
    },
    "demand": {
        "values": [1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 0],
        "components": [
            [0.73333331, 0.92904762, -0.19571431],
            [0.33333335, 0.92904762, -0.59571427],
            [0.73333331, 0.92904762, -0.19571431],
            [0.26666669, 0.92904762, -0.66238093],
            [0.26666669, 0.92904762, -0.66238093],
        ],
        "selection": "weighted=0,smooth=0,ma=4,seasonal=0",
        "scores": [1.260350596],
        "automatic": [0.6] * 5,
    },
    "sales": {
        "values": [
            104.2823, 99.4424, 96.0116, 102.075, 103.9751, 103.6868, 100.0361, 103.8333,
            107.4616, 104.8009, 101.849, 105.2941, 110.8282, 107.7113, 103.3871, 109.5156,
            110.8781, 108.6031, 106.8722, 108.5172, 113.0644, 109.799, 108.335, 112.1741,
            114.094, 111.6293,
        ],
        "components": [
            [108.44692, 112.93119, -4.4842648],
            [112.82603, 113.41978, -0.59374992],
            [116.30878, 113.91049, 2.3982865],
            [113.38811, 114.40333, -1.0152211],
            [115.36318, 116.39608, -1.0329049],
        ],
        "selection": "weighted=1,smooth=0,ma=default,seasonal=1",
        "scores": [0.008197112983],
        "automatic": [109.02328, 112.95508, 116.24576, 113.43891, 115.40817],
    },
}
# fmt: on


# Check a full cycle plus the end of the following cycle.
STEPS = [0, 1, 2, 3, 7]


@pytest.fixture(params=MFLES)
def mfles_series(request, series_frames):
    case = MFLES[request.param]
    history, future = series_frames(case["values"])
    return history, future, case


def test_mfles_decomposition_on_original_scale(mfles_series):
    history, future, case = mfles_series
    model = models.MFLES(season=4)
    state = model.fit_frame(history, ["id"], "t", "y")

    forecast = model.predict_frame(state, future, ["id"], "t")
    components = model.predict_frame(state, future, ["id"], "t", components=True)

    result = forecast.select("pred").hstack(components.select("trend", "seasonal"))
    np.testing.assert_allclose(result[STEPS], case["components"], rtol=1e-3)


def test_auto_mfles_temporal_selection(mfles_series):
    history, future, case = mfles_series
    model = models.AutoMFLES(season=4, test_size=8)

    state = model.fit_frame(history, ["id"], "t", "y")
    forecast = model.predict_frame(state, future, ["id"], "t")

    assert state["selected"].item() == case["selection"]
    # Fewer than four observations after the validation split disables search.
    np.testing.assert_allclose(state["params"][0], case["scores"], rtol=1e-6)
    np.testing.assert_allclose(forecast["pred"][STEPS], case["automatic"], rtol=1e-3)


def test_auto_mfles_rejects_empty_holdout():
    with pytest.raises(ValueError, match="test_size"):
        models.AutoMFLES(test_size=0)


@pytest.fixture
def updated_mfles():
    model = models.AutoMFLES(season=[4, 7], test_size=3)
    t = np.arange(60)
    history = pl.DataFrame({"id": "a", "t": t, "y": 2 + np.sin(t) + t % 4})
    initial = model.fit_frame(history.head(50), ["id"], "t", "y")
    updated = model.update_frame(initial, history, ["id"], "t", "y")
    return model, initial, updated


def test_auto_mfles_update_reuses_search_result(updated_mfles):
    _, initial, updated = updated_mfles

    assert_frame_equal(updated.select("selected", "params"), initial.select("selected", "params"))
    assert len(updated["fitted"][0]) == 60


def test_auto_mfles_forecasts_beyond_validation_horizon(updated_mfles):
    model, _, updated = updated_mfles
    future = pl.DataFrame({"id": "a", "t": range(60, 71)})

    forecast = model.predict_frame(updated, future, ["id"], "t")
    components = model.predict_frame(updated, future, ["id"], "t", components=True)

    assert len(forecast) == 11
    total = components["trend"] + components["seasonal"]
    np.testing.assert_allclose(forecast["pred"], total, rtol=1e-12, atol=0)
