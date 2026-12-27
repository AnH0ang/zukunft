"""Numerical references for native SARIMAX and structural time series."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models.statespace import SARIMAX, UnobservedComponents


# statsmodels 0.15.0, model.filter(params, transformed=False) on the same
# 16 observations, followed by get_forecast(3, exog=x[16:]). Holding the
# parameters fixed checks state initialization independently of optimization.
@pytest.mark.parametrize(
    "model, params, loglik, mean, variance",
    [
        (
            SARIMAX(
                order=(1, 1, 1),
                seasonal_order=(1, 1, 1, 3),
                trend="ct",
                measurement_error=True,
                known="x",
            ),
            [0.25, -0.1, 0.3, -0.25, 0.1, 0.4, -0.23, 0.7, 0.5],
            -74.4202159064,
            [17.1523805307, 17.0854855782, 14.3937364101],
            [1.3103549211, 1.8469596532, 2.4810981734],
        ),
        (
            SARIMAX(
                order=(2, 0, 2),
                seasonal_order=(1, 0, 0, 4),
                trend="ct",
                enforce_stationarity=False,
                enforce_invertibility=False,
                known="x",
            ),
            [0.25, -0.1, 0.3, -0.25, 0.1, 0.4, -0.23, 0.7, 0.5],
            -1188.9417396110,
            [8.5651572472, 10.0129876229, 13.1457688190],
            [0.2500628217, 0.2556453864, 0.2626427542],
        ),
        (
            UnobservedComponents(
                "local linear trend", seasonal=4, cycle=True, autoregressive=2, known="x"
            ),
            [0.55, 0.3, 0.2, 0.1, 0.5, -0.35, 0.2, 0.15, 0.4],
            -23.1705540818,
            [18.2076741873, 23.0234906924, 22.8433328234],
            [2.2642240252, 3.0152625691, 3.6745845230],
        ),
        (
            UnobservedComponents(
                "random walk with drift", seasonal=3, stochastic_seasonal=False, known="x"
            ),
            [0.68, 0.22],
            -141.1664025596,
            [19.7999998770, 21.9999998303, 22.1999999030],
            [0.5548799972, 1.1097599934, 1.6646399915],
        ),
    ],
)
def test_fixed_gaussian_systems(model, params, loglik, mean, variance):
    y = np.array([3, 9, 7, 8, 7, 13, 11, 9, 11, 16, 14, 15, 14, 17, 21, 19.0])
    x = np.arange(19).reshape(-1, 1) % 3
    training = model.system(np.asarray(params), x[:16], 0, 16, 1)
    loss, _, prior = training.run(16, y=y)
    future = model.system(np.asarray(params), x[16:], 16, 3, 1)
    _, (pred, var), _ = future.run(3, prior=prior)
    np.testing.assert_allclose(-loss, loglik, atol=1e-6, rtol=0)
    np.testing.assert_allclose(pred, mean, atol=1e-7, rtol=0)
    np.testing.assert_allclose(var, variance, atol=1e-7, rtol=0)


# statsmodels 0.15.0, fit(disp=False).get_forecast(3).conf_int(alpha=0.2).
@pytest.mark.parametrize(
    "model, mean, lower",
    [
        (
            SARIMAX(order=(0, 1, 0), seasonal_order=(0, 1, 1, 4)),
            [30.37752956, 36.01553230, 31.13738741],
            [28.99220327, 34.05639124, 28.73794195],
        ),
        (
            UnobservedComponents("random walk with drift", seasonal=4),
            [30.53020543, 36.07896934, 31.25264676],
            [29.18761862, 34.29885213, 29.11537697],
        ),
        (
            UnobservedComponents("deterministic trend", cycle=True, autoregressive=2),
            [30.69891579, 35.77863226, 31.03008888],
            [29.72921871, 34.80832899, 30.06045026],
        ),
    ],
)
@pytest.mark.parametrize("rounded", [False, True], ids=["original", "rounded"])
def test_estimated_seasonality(model, mean, lower, rounded):
    t = np.arange(92)
    noise = np.random.default_rng(42).normal(size=len(t))
    y = 3 + 0.3 * t + 5 * np.sin(t * np.pi / 2) + noise
    if rounded:
        # Roundoff in the input should not change the fitted cycle.
        y = y.round(13)
    frame = pl.DataFrame({"id": 0, "t": t, "y": y})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    fc = zk.Forecaster({"m": model})
    result = fc.forecast(panel, 3, quantiles=[0.1, 0.9])
    np.testing.assert_allclose(result["pred"], mean, atol=5e-4, rtol=0)
    np.testing.assert_allclose(result["q0.1"], lower, atol=5e-4, rtol=0)


@pytest.mark.parametrize(
    "model",
    [
        SARIMAX(order=(0, 1, 0), seasonal_order=(0, 1, 0, 4)),
        UnobservedComponents("local linear trend", seasonal=4),
    ],
)
def test_negligible_innovations_remain_finite_with_diffuse_priors(model):
    frame = pl.DataFrame({"id": 0, "t": range(24), "y": range(24)})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    result = zk.Forecaster({"m": model}).forecast(panel, 2, quantiles=[0.1, 0.9])
    np.testing.assert_allclose(result["pred"], [24, 25], atol=1e-6)
    assert result["q0.1"].is_finite().all()
    assert result["q0.9"].is_finite().all()
