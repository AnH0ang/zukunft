"""Model settings and training boundaries for univariate state-space forecasts."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.mark.parametrize(
    "model, changes, message",
    [
        (zk.models.SARIMAX(), {"trend": "quadratic"}, "trend"),
        (zk.models.SARIMAX(), {"order": (3, 0, 0), "seasonal_order": (1, 0, 0, 3)}, "distinct"),
        (zk.models.SARIMAX(), {"order": (0, 0, 4), "seasonal_order": (0, 0, 1, 4)}, "distinct"),
        (zk.models.SARIMAX(), {"seasonal_order": (0, 0, 0, 1)}, "period"),
        (zk.models.UnobservedComponents(), {"level": "unknown"}, "level"),
        (zk.models.UnobservedComponents(), {"autoregressive": True}, "integer"),
    ],
)
def test_invalid_settings(model, changes, message):
    with pytest.raises(ValueError, match=message):
        model.replace(**changes)


@pytest.mark.parametrize(
    "model, message",
    [
        (zk.models.SARIMAX(order=(1, 1, 0), seasonal_order=(1, 1, 0, 4)), "after differencing"),
        (zk.models.SARIMAX(known="x", trend="c"), "constant regressor"),
        (zk.models.UnobservedComponents("smooth trend", seasonal=8), "more history"),
    ],
)
def test_unsuitable_history(model, message):
    frame = pl.DataFrame({"id": 0, "t": range(8), "y": range(8), "x": 1})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i", known="x")
    with pytest.raises(ValueError, match=message):
        zk.Forecaster({"m": model}).fit(panel, 1)


@pytest.mark.parametrize(
    "model",
    [
        zk.models.SARIMAX(order=(0, 1, 0), known=["x", "z"]),
        zk.models.UnobservedComponents("random walk", known=["x", "z"]),
    ],
)
def test_known_regressor_shift_affects_each_forecast_level_once(model):
    rng = np.random.default_rng(42)
    x, z = rng.normal(size=(2, 46))
    y = np.cumsum(rng.normal(size=len(x))) + 3 * x - 2 * z
    data = pl.DataFrame({"id": 0, "t": range(len(y)), "y": y, "x": x, "z": z})
    panel = zk.Panel(data.reverse(), keys="id", time="t", target="y", freq="1i", known=["x", "z"])
    panel = panel.as_of(41)
    fc = zk.Forecaster({"m": model})
    fitted = fc.fit(panel, 4)
    baseline = fitted.predict()
    future = pl.col("t") > 41
    changed = data.with_columns(y=pl.when(future).then(1e8).otherwise("y"))
    assert_frame_equal(baseline, fc.forecast(panel.replace(frame=changed), 4))
    scenario = changed.with_columns(x=pl.when(future).then(pl.col("x") + 1).otherwise("x"))
    revised = fitted.predict(data=panel.replace(frame=scenario))
    # With random-walk residuals the coefficient is OLS on first differences.
    dx = np.diff(np.column_stack((x, z))[:42], axis=0)
    beta = np.linalg.lstsq(dx, np.diff(y[:42]), rcond=None)[0]
    np.testing.assert_allclose(revised["pred"] - baseline["pred"], beta[0], atol=1e-4)


def test_short_ma_series_uses_a_finite_start_without_an_auxiliary_regression():
    data = pl.DataFrame({"id": 0, "t": range(2), "y": [1.0, -0.1]})
    panel = zk.Panel(data, keys="id", time="t", target="y", freq="1i")
    fc = zk.Forecaster({"ma": zk.models.SARIMAX(order=(0, 0, 1))})
    result = fc.forecast(panel, 3, quantiles=[0.1])
    assert result["q0.1"].is_finite().all()
    # An MA(1) shock cannot affect the mean beyond the first step.
    np.testing.assert_array_equal(result["pred"][1:], [0.0, 0.0])


def test_explosive_ar_start_is_replaced_before_constrained_estimation():
    data = pl.DataFrame({"id": 0, "t": range(5), "y": [1, 2, 4, 8, 16]})
    panel = zk.Panel(data, keys="id", time="t", target="y", freq="1i")
    forecast = zk.Forecaster({"ar": zk.models.SARIMAX()}).forecast(panel, 3)
    # OLS gives phi=2. Stationarity gives a decaying forecast.
    first, second, third = forecast["pred"]
    assert 0 < third < second < first < 16
    assert second / first == pytest.approx(third / second)


def test_linear_time_term_extrapolates_the_training_index():
    t = np.arange(10)
    y = 2 + 0.2 * np.maximum(t, 1) + 0.5 * np.sin(t)
    data = pl.DataFrame({"id": 0, "t": t, "y": y})
    panel = zk.Panel(data, keys="id", time="t", target="y", freq="1i")
    model = zk.models.SARIMAX(order=(0, 0, 0), trend="ct")
    forecast = zk.Forecaster({"trend": model}).forecast(panel, 3)
    # The first prior uses the same intercept as the first transition.
    design = np.column_stack((np.ones(len(t)), np.maximum(t, 1)))
    intercept, slope = np.linalg.lstsq(design, y, rcond=None)[0]
    np.testing.assert_allclose(forecast["pred"], intercept + slope * np.arange(10, 13), atol=0.001)
