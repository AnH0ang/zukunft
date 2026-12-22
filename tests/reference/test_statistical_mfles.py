"""StatsForecast 2.1.1 MFLES components and temporal model selection."""

import numpy as np
import polars as pl
import pytest

from zukunft import models


# Forecast rows contain the mean, trend and seasonal component on the original scale.
# fmt: off
@pytest.mark.parametrize(
    "values, components, selection, score, auto_forecast",
    [
        pytest.param(
            [2, 1, 3, 7, 6],
            [
                [2.5157074, 5.9512247, -3.4355173],
                [7.061615, 7.061615, 0],
                [15.417129, 8.379184, 7.0379446],
                [11.480711, 9.9425875, 1.5381235],
                [22.759334, 19.710162, 3.0491723],
            ],
            "weighted=1,smooth=1,ma=default,seasonal=1", None,
            [2.5320339, 7.2946935, 16.345613, 12.848543, 28.548795],
            id="short",
        ),
        pytest.param(
            [0, 0, 4, 0, 2, 0, 0, 7, 0, 1],
            [
                [2.0626505, -0.24484626, 2.3074967],
                [3.5003019, -0.24469534, 3.7449972],
                [0.72961911, -0.24454441, 0.97416352],
                [0.33393736, -0.24439349, 0.57833085],
                [0.33454106, -0.24378979, 0.57833085],
            ],
            "weighted=1,smooth=1,ma=default,seasonal=1", None,
            [1.4797756, 4.4797756, 0.87977558, 0.72977558, 0.72977558],
            id="intermittent",
        ),
        pytest.param(
            [1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 0],
            [
                [0.73333331, 0.92904762, -0.19571431],
                [0.33333335, 0.92904762, -0.59571427],
                [0.73333331, 0.92904762, -0.19571431],
                [0.26666669, 0.92904762, -0.66238093],
                [0.26666669, 0.92904762, -0.66238093],
            ],
            "weighted=0,smooth=0,ma=4,seasonal=0", 1.260350596,
            [0.6, 0.6, 0.6, 0.6, 0.6],
            id="demand",
        ),
        pytest.param(
            [
                104.2823, 99.4424, 96.0116, 102.075, 103.9751, 103.6868, 100.0361, 103.8333,
                107.4616, 104.8009, 101.849, 105.2941, 110.8282, 107.7113, 103.3871, 109.5156,
                110.8781, 108.6031, 106.8722, 108.5172, 113.0644, 109.799, 108.335, 112.1741,
                114.094, 111.6293,
            ],
            [
                [108.44692, 112.93119, -4.4842648],
                [112.82603, 113.41978, -0.59374992],
                [116.30878, 113.91049, 2.3982865],
                [113.38811, 114.40333, -1.0152211],
                [115.36318, 116.39608, -1.0329049],
            ],
            "weighted=1,smooth=0,ma=default,seasonal=1", 0.008197112983,
            [109.02328, 112.95508, 116.24576, 113.43891, 115.40817],
            id="sales",
        ),
    ],
)
# fmt: on
def test_mfles_reference(values, components, selection, score, auto_forecast):
    n = len(values)
    history = pl.DataFrame({"id": 1, "t": range(n), "y": values})
    future = pl.DataFrame({"id": 1, "t": range(n, n + 8)})
    # Check a full cycle plus the end of the following cycle.
    steps = [0, 1, 2, 3, 7]
    model = models.MFLES(season=4)
    state = model.fit_frame(history, ["id"], "t", "y")
    forecast = model.predict_frame(state, future, ["id"], "t")
    parts = model.predict_frame(state, future, ["id"], "t", components=True)
    actual = forecast.select("pred").hstack(parts.select("trend", "seasonal"))
    np.testing.assert_allclose(actual[steps], components, rtol=1e-3)

    auto = models.AutoMFLES(season=4, test_size=8)
    state = auto.fit_frame(history, ["id"], "t", "y")
    assert state["selected"][0] == selection
    # Fewer than four observations after the validation split disables search.
    if score is None:
        assert state["params"][0].to_list() == []
    else:
        np.testing.assert_allclose(state["params"][0], [score], rtol=1e-6)
    result = auto.predict_frame(state, future, ["id"], "t")
    np.testing.assert_allclose(result["pred"][steps], auto_forecast, rtol=1e-3)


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
