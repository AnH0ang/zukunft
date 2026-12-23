"""Native regression and decomposition forecasts against statsmodels 0.15.0."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.fixture
def panel():
    t = np.arange(26)
    history = [2, 3, 5, 4, 3, 4, 7, 6, 4, 6, 10, 5, 9, 8, 12, 10, 5, 9, 14, 11]
    frame = pl.DataFrame(
        {
            "id": "a",
            "t": t,
            "y": history + [10000] * 6,
            "x": np.sin(t * 0.37),
            "z": np.cos(t * 0.22),
        }
    ).reverse()
    return zk.Panel(frame, keys="id", time="t", target="y", known=["x", "z"], freq="1i").as_of(19)


# ARDL.fit().get_prediction(20, 24), including exog_oos for the causal fit.
@pytest.mark.parametrize(
    "model, point, lower, last",
    [
        (
            zk.models.ARDL(1, 2, "ct", causal=True, known=["x", "z"]),
            [16.087201527, 19.378842553, 24.427064871, 30.088418647, 36.400036845],
            [13.706757844, 16.907449289, 21.948729097, 27.609543050, 33.921119214],
            [10.739112845, 10.934107045, 11.811405941],
        ),
        (
            zk.models.ARDL(0, trend="ctt"),
            [11.802631579, 12.301879699, 12.804887218, 13.311654135, 13.822180451],
            [9.319941322, 9.819189442, 10.322196961, 10.828963878, 11.339490194],
            [10.327443609, 10.815413534, 11.307142857],
        ),
        (zk.models.ARDL(0, trend="n"), [0] * 5, [-9.730513092] * 5, [0] * 3),
    ],
)
def test_ardl(panel, model, point, lower, last):
    fitted = zk.Forecaster({"lags": model}).fit(panel, 5)

    pred = fitted.predict(quantiles=[0.1])
    insample = fitted.insample()

    assert insample["t"].min() == max(model.lags, model.order)
    np.testing.assert_allclose(insample["pred"].tail(3), last, atol=1e-8)
    np.testing.assert_allclose(pred["pred"], point, atol=1e-8)
    np.testing.assert_allclose(pred["q0.1"], lower, atol=1e-8)


# STLForecast(y, ARIMA, period=4, ...).fit().get_prediction(20, 25).
@pytest.mark.parametrize(
    "model, point, lower, last",
    [
        (
            zk.models.STLForecast(4, robust=True),
            [5.654398176, 7.847132761, 11.968220108, 8.495497138, 3.824353106, 6.509915300],
            [3.212455429, 4.822744221, 8.674763007, 5.067013907, 0.325909460, 2.974684918],
            [7.368962752, 12.810622422, 9.980122623],
        ),
        (
            zk.models.STLForecast(4, (0, 1, 0), fit_kwargs={"inner_iter": 3, "outer_iter": 1}),
            [6.791112990, 9.551315232, 14.169064468, 11, 6.791112990, 9.551315232],
            [4.235829247, 5.937598306, 9.743183197, 5.889432513, 1.077324838, 3.292173913],
            [7.760202242, 13.617749236, 10.830935532],
        ),
    ],
)
def test_stl_restores_each_cycle_and_fitted_value(panel, model, point, lower, last):
    fitted = zk.Forecaster({"stl": model}).fit(panel, 6)

    pred = fitted.predict(quantiles=[0.1])

    np.testing.assert_allclose(fitted.insample()["pred"].tail(3), last, atol=2e-4)
    np.testing.assert_allclose(pred["pred"], point, atol=2e-4)
    np.testing.assert_allclose(pred["q0.1"], lower, atol=2e-4)


@pytest.mark.parametrize(
    "model, options, error",
    [
        (zk.models.ARDL(), {"maxiter": 5}, "no fit options"),
        (zk.models.STLForecast(4), {"inner_iter": 0}, "inner_iter"),
        (zk.models.STLForecast(4), {"outer_iter": -1}, "outer_iter"),
        (zk.models.STLForecast(4), {"unknown": 2}, "Unknown fit options"),
    ],
)
def test_unsupported_fit_options(model, options, error):
    with pytest.raises(ValueError, match=error):
        model.replace(fit_kwargs=options)


def test_stl_conflicting_constant(panel):
    panel = panel.replace(frame=panel.frame.with_columns(x=pl.lit(1.0)))
    with pytest.raises(ValueError, match="constant regressor"):
        zk.models.STLForecast(4, known="x").fit(panel, 1)


@pytest.mark.parametrize(
    "model, error",
    [
        (zk.models.ARDL(20), "maximum lag"),
        (zk.models.ARDL(10), "more regressors"),
        (zk.models.STLForecast(21), "complete season"),
    ],
)
def test_short_history(panel, model, error):
    with pytest.raises(ValueError, match=error):
        model.fit(panel, 1)
