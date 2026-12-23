"""Fit-time and construction checks for the segmented trend model."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize(
    "kwargs",
    [
        {"growth": "logistic"},
        {"growth": "flat", "cap": 100},
        {"growth": "logistic", "cap": -1},
        {"n_changepoints": 1.5},
        {"seed": True},
        {"changepoint_range": 0},
        {"changepoints": [3, 2]},
        {"changepoints": [1], "growth": "flat"},
        {"seasonality_prior_scale": float("inf")},
        {"weekly_seasonality": -1},
        {"seasonalities": [(30, 0)]},
        {"daily_seasonality": "on"},
    ],
)
def test_bad_settings(kwargs):
    with pytest.raises(ValueError):
        zk.models.Prophet(**kwargs)


def test_prophet_requires_interior_breaks_and_distinct_dates():
    panel = zk.datasets.synthetic(n_series=1, length=24, h=3).train
    with pytest.raises(ValueError, match="inside"):
        zk.models.Prophet(changepoints=[25]).fit(panel, 3)
    with pytest.raises(ValueError, match="distinct"):
        zk.models.Prophet().fit(
            panel.as_of(panel.frame.select(panel.time).first().collect().item()), 3
        )


def test_subdaily_calendar_and_new_future_regressors():
    t = np.arange(78)
    dates = np.datetime64("2025-01-01T00:00", "us") + t * np.timedelta64(1, "h")
    x = (t % 11 == 0).astype(float)
    y = 4 * x + np.cos(2 * np.pi * t / 24)
    frame = pl.DataFrame({"id": "a", "t": dates, "y": y, "x": x})
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1h", known="x").as_of(
        frame["t"][71]
    )
    fitted = zk.Forecaster({"m": zk.models.Prophet(known="x", n_changepoints=0)}).fit(panel, 6)
    np.testing.assert_allclose(fitted.predict()["pred"], y[-6:], atol=1e-6)
    revised = panel.replace(
        frame=panel.frame.with_columns(
            x=pl.when(pl.col("t") > frame["t"][71]).then(pl.col("x") + 1).otherwise("x")
        )
    )
    np.testing.assert_allclose(fitted.predict(data=revised)["pred"], y[-6:] + 4, atol=1e-6)


def test_iteration_limit_warns_and_preserves_a_finite_fit():
    panel = zk.datasets.synthetic(n_series=1, length=40, h=3).train
    fc = zk.Forecaster({"m": zk.models.Prophet(max_iter=1)})
    with pytest.warns(RuntimeWarning, match="iteration limit"):
        result = fc.forecast(panel, 3)
    assert result["pred"].is_finite().all()


def test_logistic_growth_respects_capacity():
    t = np.arange(60)
    values = 10 / (1 + np.exp(-0.2 * (t - 25))) + np.sin(t) * 0.1
    panel = zk.Panel(
        pl.DataFrame({"id": "a", "t": t, "y": values}), keys="id", time="t", target="y", freq="1i"
    )
    model = zk.models.Prophet(growth="logistic", cap=10, trend_only=True, weekly_seasonality=False)
    pred = zk.Forecaster({"m": model}).forecast(panel, 5)
    assert pred["pred"].is_between(9.9, 10.0).all()


def test_prophet_preserves_nanosecond_steps():
    times = pl.Series(
        "t", range(1_700_000_000_000_000_001, 1_700_000_000_000_000_021), dtype=pl.Datetime("ns")
    )
    panel = zk.Panel(
        pl.DataFrame({"id": "a", "t": times, "y": np.arange(20)}),
        keys="id",
        time="t",
        target="y",
        freq="1ns",
    )
    forecast = zk.Forecaster({"m": zk.models.Prophet(n_changepoints=0)}).forecast(panel, h=2)
    np.testing.assert_allclose(forecast["pred"], [20, 21])


def test_multiplicative_effect_with_a_trend_crossing_zero():
    t = np.arange(60)
    values = (t - 28) * (1.0 + 0.6 * np.sin(t * (2 * np.pi / 7)))
    panel = zk.Panel(
        pl.DataFrame({"id": "a", "t": t, "y": values}), keys="id", time="t", target="y", freq="1i"
    )
    model = zk.models.Prophet(n_changepoints=0, seasonality_mode="multiplicative")
    pred = zk.Forecaster({"m": model}).forecast(panel, 1)
    np.testing.assert_allclose(
        pred["pred"], 32 * (1 + 0.6 * np.sin(60 * (2 * np.pi / 7))), atol=1e-6
    )


def test_multiplicative_fit_with_a_small_initial_level():
    # A nearly zero mean can make the first multiplicative update too large.
    values = np.random.default_rng(2).normal(size=24)
    panel = zk.Panel(
        pl.DataFrame({"id": "a", "t": range(len(values)), "y": values}),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )
    model = zk.models.Prophet(seasonality_mode="multiplicative")
    fit = model.fit(panel, 2)
    residuals = values - fit.insample()["pred"].to_numpy()
    assert np.sum(residuals**2) < np.sum((values - values.mean()) ** 2)
