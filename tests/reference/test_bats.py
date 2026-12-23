"""Analytic references for the additive BATS equations of De Livera et al. (2011)."""

from statistics import NormalDist

import numpy as np
import polars as pl
import pytest
from numpy.testing import assert_allclose

from zukunft import models


@pytest.mark.parametrize("log", [False, True])
def test_bats_recovers_exact_multiseasonal_trend(series_frames, log):
    t = np.arange(72)
    trend = 2 + t / 64
    cycles = np.array([3, -1, -2])[t % 3] / 8 + np.array([-1, 0, 3, -2])[t % 4] / 4
    values = np.exp(trend + cycles) if log else trend + cycles
    # Training ends mid-cycle for both periods.
    history, future = series_frames(values[:59], h=13)
    model = models.BATS(
        season=[4, 3],
        use_box_cox=log,
        box_cox_bounds=(0.0, 0.0),
        use_trend=True,
        use_damped_trend=False,
        use_arma_errors=False,
    )
    state = model.fit_frame(history, ["id"], "t", "y")
    fitted = model.insample_frame(state, history, ["id"], "t")
    forecast = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])
    parts = model.predict_frame(state, future, ["id"], "t", components=True)
    assert_allclose(fitted["pred"], values[:59], atol=1e-8)
    for name in ("pred", "q0.1", "q0.9"):
        assert_allclose(forecast[name], values[59:], atol=1e-8)
    assert_allclose(parts["trend"], (np.exp(trend) if log else trend)[59:])
    assert_allclose(parts["trend"] + parts["seasonal"], forecast["pred"])


def test_bats_forecast_variance_and_paths_follow_damped_seasonal_impulse(series_frames):
    # A shock at time zero adds alpha to each later level, a geometrically
    # damped slope, and gamma at each subsequent occurrence of its phase.
    t = np.arange(48)
    y = 8 + np.sin(t) + np.sqrt(t) + np.random.default_rng(42).normal(size=len(t))
    h = 12
    history, future = series_frames(y, h=h)
    model = models.BATS(
        season=4, use_box_cox=False, use_trend=True, use_damped_trend=True, use_arma_errors=False
    )
    state = model.fit_frame(history, ["id"], "t", "y")
    alpha, beta, phi, gamma = state["params"][0]
    lag = np.arange(1, h)
    response = alpha + beta * np.cumsum(phi**lag) + gamma * (lag % 4 == 0)
    impulse = np.r_[1, response]
    forecast = model.predict_frame(state, future, ["id"], "t", [0.1, 0.9])
    width = NormalDist().inv_cdf(0.9) * state["sigma"][0] * np.sqrt(np.cumsum(impulse**2))
    assert_allclose(forecast["q0.9"] - forecast["pred"], width)
    assert_allclose(forecast["pred"] - forecast["q0.1"], width)
    shocks = pl.concat([future, future]).with_columns(
        sample=np.repeat([0, 1], h), error=np.r_[1.0, np.zeros(2 * h - 1)]
    )
    paths = model.propagate(state, shocks, ["id"], "t", h)
    assert_allclose(paths["error"], np.r_[impulse, np.zeros(h)], atol=1e-10)


def test_bats_ar_errors_propagate_into_level_and_observation(series_frames):
    # For BATS with AR(1) errors, d[t+h|t] = rho**h * d[t]. The level
    # accumulates alpha times the disturbances up to the preceding step.
    values = np.random.default_rng(11).normal(size=72)
    for i in range(1, len(values)):
        values[i] -= 0.85 * values[i - 1]
    history, future = series_frames(values, h=8)
    model = models.BATS(use_box_cox=False, use_trend=False)
    state = model.fit_frame(history, ["id"], "t", "y")
    assert "arma=(1,0)" in state["selected"][0]
    alpha, _, _, rho = state["params"][0]
    level = values.mean()
    disturbance = 0.0
    predicted = []
    for value in values:
        predicted.append(level + rho * disturbance)
        disturbance = value - level
        level += alpha * disturbance
    assert_allclose(state["fitted"][0], predicted, atol=1e-10)
    effects = disturbance * rho ** np.arange(1, 9)
    expected = level + alpha * np.r_[0, np.cumsum(effects[:-1])] + effects
    forecast = model.predict_frame(state, future, ["id"], "t")
    assert_allclose(forecast["pred"], expected, atol=1e-10)


def test_monthly_bats_sktime_reference(series_frames):
    # sktime 1.3.0 BATS(sp=12), linear undamped trend, no transform or ARMA.
    # Initial levels and seasonal effects are estimated by different optimizers.
    t = np.arange(60)
    y = 100 + 1.23 * t + 7 * np.sin(t * np.pi / 6) + np.random.default_rng(42).normal(size=len(t))
    history, future = series_frames(y, h=3)
    model = models.BATS(
        season=12, use_box_cox=False, use_trend=True, use_damped_trend=False, use_arma_errors=False
    )
    state = model.fit_frame(history, ["id"], "t", "y")
    pred = model.predict_frame(state, future, ["id"], "t", [0.1])
    assert_allclose(pred["pred"], [173.77677794, 178.18941380, 182.38109979], atol=0.28)
    assert_allclose(pred["q0.1"], [172.91872670, 177.33135220, 181.52285853], atol=0.24)


@pytest.mark.parametrize(("power", "expected"), [(1.0, [0, -1, -2]), (0.5, [0, 0, 0])])
def test_bats_positive_powers_keep_quantiles_on_target_scale(series_frames, power, expected):
    # Both series have a linearly decreasing trend on the transformed scale.
    history, future = series_frames(np.arange(6.0, 0.0, -1.0) ** (1 / power), h=3)
    model = models.BATS(
        use_box_cox=True,
        box_cox_bounds=(power, power),
        use_trend=True,
        use_damped_trend=False,
        use_arma_errors=False,
    )
    state = model.fit_frame(history, ["id"], "t", "y")
    forecast = model.predict_frame(state, future, ["id"], "t", [0.01, 0.99])
    for name in ("pred", "q0.01", "q0.99"):
        assert_allclose(forecast[name], expected, atol=1e-10)


def test_bats_negative_power_reports_undefined_upper_tail(series_frames):
    history, future = series_frames([10, 14, 8, 12, 16, 4, 5, 12, 16, 42, 1, 14, 18], h=3)
    model = models.BATS(
        use_box_cox=True, box_cox_bounds=(-1, -1), use_trend=False, use_arma_errors=False
    )
    state = model.fit_frame(history, ["id"], "t", "y")
    valid = model.predict_frame(state, future, ["id"], "t", [0.1, 0.5])
    assert_allclose(valid["q0.5"], valid["pred"])
    assert (valid["q0.1"] < valid["pred"]).all()
    # The inverse 1/(1-x) diverges at x=1. Returning x unchanged would put
    # the upper quantile below the median.
    with pytest.raises(ValueError, match=r"Box-Cox.*domain"):
        model.predict_frame(state, future, ["id"], "t", [0.99])
