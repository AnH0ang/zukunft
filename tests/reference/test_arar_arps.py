"""ARAR and Arps rate decline forecasts from sktime 1.3.0."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def fit(y, model):
    frame = pl.DataFrame({"id": "a", "t": np.arange(len(y)), "y": y}).reverse()
    panel = zk.Panel(frame, keys="id", time="t", target="y", freq="1i")
    return zk.Forecaster({"m": model}).fit(panel, 4)


@pytest.mark.parametrize(
    "model, n, point, lower",
    [
        (
            zk.models.ARAR(),
            82,
            [193.498035624, 198.916601953, 203.632389714, 210.741993746],
            [191.550100873, 196.550349034, 201.091228659, 208.121737391],
        ),
        (
            zk.models.ARAR(max_ar_depth=9, max_lag=15),
            31,
            [-0.075104646, 0.104342784, 0.027626985, 0.238307626],
            [-1.073367670, -0.894567752, -0.971284391, -0.760603752],
        ),
    ],
)
def test_arar_forecaster(model, n, point, lower):
    t = np.arange(n)
    y = np.random.default_rng(42).normal(size=n)
    if n == 82:
        y = 100 + 1.23 * t + 7 * np.sin(t * np.pi / 6) + y
    fitted = fit(y, model)

    pred = fitted.predict(quantiles=[0.1, 0.5])

    np.testing.assert_allclose(pred["pred"], point, atol=1e-8)
    np.testing.assert_allclose(pred["q0.1"], lower, atol=1e-8)
    np.testing.assert_allclose(pred["q0.5"], pred["pred"])
    assert fitted.residuals()["residual"].is_finite().all()


# sktime.forecasting.arps_dca, predict and predict_quantiles with 256 draws and seed 7.
@pytest.mark.parametrize(
    "model, point, lower, upper",
    [
        (
            zk.models.ArpsExponential(),
            [14.261973735, 13.681463235, 13.124581474, 12.590366681],
            [13.756858011, 13.182964513, 12.633012073, 12.106001946],
            [14.854465858, 14.269481109, 13.707533684, 13.166971842],
        ),
        (
            zk.models.ArpsHarmonic(anchor="additive"),
            [16.593202465, 16.227112175, 15.875009673, 15.536108309],
            [16.397197566, 16.032059891, 15.680981809, 15.343166615],
            [16.825143617, 16.457518176, 16.103825795, 15.762709127],
        ),
        (
            zk.models.ArpsHyperbolic(anchor="multiplicative"),
            [16.574640891, 16.191078652, 15.822557579, 15.468253918],
            [16.325070084, 15.940133566, 15.562440876, 15.193069241],
            [16.928563270, 16.548848887, 16.185403906, 15.841676033],
        ),
        (
            zk.models.ArpsHyperbolic(output="cumulative", base_np=500),
            [500, 517.394594049, 534.389967899, 551.001650185],
            [500, 517.128843365, 533.857106543, 550.196741587],
            [500, 517.772469535, 535.149663552, 552.146837799],
        ),
    ],
)
def test_arps_decline_and_quantiles(model, point, lower, upper, tmp_path):
    t = np.arange(38)
    y = 75 * (1 + 0.7 * 0.067 * t) ** (-1 / 0.7) + np.random.default_rng(42).normal(size=len(t))
    fitted = fit(y, model.replace(random_state=7, n_samples=256))

    result = fitted.predict(quantiles=[0.1, 0.9])

    np.testing.assert_allclose(result["pred"], point, atol=2e-6)
    np.testing.assert_allclose(result["q0.1"], lower, atol=2e-6)
    np.testing.assert_allclose(result["q0.9"], upper, atol=2e-6)
    assert fitted.insample().height == len(t)
    fitted.save(tmp_path)
    assert_frame_equal(zk.load(tmp_path).predict(quantiles=[0.1, 0.9]), result)
