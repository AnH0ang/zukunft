"""Theta lines and weighted forecasts from sktime 1.3.0 ThetaModularForecaster."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


def test_separate_theta_lines():
    t = np.arange(32)
    y = 10 + 0.5 * t + 2 * np.sin(t) + np.random.default_rng(42).normal(size=len(t))
    panel = zk.Panel(
        pl.DataFrame({"id": "a", "t": t, "y": y}), keys="id", time="t", target="y", freq="1i"
    )
    model = zk.models.ThetaModular(
        [0, 3], [zk.models.PolynomialTrend(), zk.models.Naive()], weights=[2, 1]
    )
    fit = zk.Forecaster({"weighted": model, "default": zk.models.ThetaModular()}).fit(panel, 3)
    pred = fit.predict()
    np.testing.assert_allclose(
        pred.filter(model="weighted")["pred"], [24.61887013475, 24.95223057653, 25.28559101831]
    )
    # The default uses Zukunft's optimized SES, initialized at the first observation.
    np.testing.assert_allclose(
        pred.filter(model="default")["pred"],
        [24.5355300411, 24.78555037248, 25.03557070382],
        atol=0.012,
    )
    assert fit.insample().filter(model="weighted").height == len(y) - 1
    assert model.bind("1i").forecasters is not None
    median = model.replace(aggfunc="median", weights=None)
    actual = zk.Forecaster({"m": median}).forecast(panel, 3)["pred"]
    trend = np.polyval(np.polyfit(t, y, 1), np.arange(35))
    np.testing.assert_allclose(actual, (trend[32:] + 3 * y[-1] - 2 * trend[31]) / 2)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"theta_values": []},
        {"forecasters": [zk.models.Naive()]},
        {"weights": [0, 0]},
        {"aggfunc": "max", "weights": [0, 1]},
        {"weights": [1, -2]},
        {
            "forecasters": [
                zk.models.Naive(),
                zk.models.ForecastKnownValues(pl.DataFrame({"t": [1], "y": [1]})),
            ]
        },
    ],
)
def test_invalid_lines(kwargs):
    with pytest.raises((ValueError, TypeError)):
        zk.models.ThetaModular(**kwargs)


def test_need_history():
    p = zk.Panel(
        pl.DataFrame({"id": "s", "t": [0], "y": [1]}), keys="id", time="t", target="y", freq="1i"
    )
    with pytest.raises(ValueError, match="two observations"):
        zk.models.ThetaModular().fit(p, 3)


def test_combined_intervals_require_calibration():
    panel = zk.datasets.synthetic(n_series=1, length=20, h=2).train
    fitted = zk.models.ThetaModular().fit(panel, 2)
    with pytest.raises(ValueError, match="conformal"):
        fitted.predict(panel, 2, [0.25, 0.75])
