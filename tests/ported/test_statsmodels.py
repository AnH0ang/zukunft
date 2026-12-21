"""Rewritten from statsmodels/statsmodels at 278ff9950636cdd4939b4055e339a8e681d79cab.

statsmodels/tsa/holtwinters/tests/test_holtwinters.py, test_simple_exp_smoothing and
test_holt_damp_r. The latter uses the reference fitted states and forecasts
from R's forecast::ets with damped additive trend.
"""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize(("alpha", "expected"), [(0.2, 484.802468), (0.6, 501.837461)])
def test_oil_production(alpha, expected):
    oil = [
        446.6565229,
        454.4733065,
        455.662974,
        423.6322388,
        456.2713279,
        440.5880501,
        425.3325201,
        485.1494479,
        506.0481621,
        526.7919833,
        514.268889,
        494.2110193,
    ]
    frame = pl.DataFrame({"year": range(1996, 2008), "oil": oil}).with_columns(id=pl.lit("oil"))
    panel = zk.Panel(frame, keys="id", target="oil", time="year", freq="1i")
    fc = zk.Forecaster({"level": zk.models.SimpleExponentialSmoothing(alpha=alpha)})
    assert fc.forecast(panel, 1)["pred"].item() == pytest.approx(expected, rel=1e-8)


def test_holt_damp_r() -> None:
    """Compare the full damped trend path to the R forecast package."""
    livestock = [
        263.917747,
        268.307222,
        260.662556,
        266.639419,
        277.515778,
        283.834045,
        290.309028,
        292.474198,
        300.830694,
        309.286657,
        318.331081,
        329.37239,
        338.883998,
        339.244126,
        328.600632,
        314.255385,
        314.459695,
        321.413779,
        329.789292,
        346.385165,
        352.297882,
        348.370515,
        417.562922,
        417.12357,
        417.749459,
        412.233904,
        411.946817,
        394.697075,
        401.49927,
        408.270468,
        414.2428,
    ]
    fitted = [
        259.3550056432622,
        270.4289967934267,
        274.8592904290865,
        267.39692512602,
        272.8973342399166,
        283.5097477537724,
        289.8173030536191,
        296.1681519198575,
        298.3242395451272,
        306.4048515803347,
        314.7385626924191,
        323.654343940681,
        334.5326742248959,
        343.9740317200002,
        344.4655083831382,
        334.0077050580596,
        319.661592666504,
        319.3896003340806,
        326.0602987063282,
        334.2979150278692,
        350.5857684386102,
        356.6778433630504,
        352.9214155841161,
        420.1387040536467,
        421.3712573771029,
        421.9291611265248,
        416.4886933168049,
        415.9872490289468,
        399.0919861792231,
        405.2020670104834,
        411.8810877289437,
    ]
    expected = [
        417.7982003051233,
        421.3426082635598,
        424.8161280628277,
        428.2201774661102,
        431.556145881327,
        434.8253949282395,
        438.0292589942138,
        441.1690457788685,
        444.2460368278302,
        447.2614880558126,
    ]
    frame = (
        pl.DataFrame({"value": livestock}).with_row_index("t").with_columns(id=pl.lit("livestock"))
    )
    model = zk.models.Holt(
        alpha=0.97402626,
        beta=0.00010006,
        phi=0.98,
        initial_level=252.59039965,
        initial_trend=6.90265918,
    )
    state = model.fit_frame(frame, ["id"], "t", "value")
    future = pl.DataFrame({"t": range(len(frame), len(frame) + 10)}).with_columns(
        id=pl.lit("livestock")
    )
    result = model.predict_frame(state, future, ["id"], "t")
    np.testing.assert_allclose(state["fitted"][0], fitted, rtol=1e-8, atol=0.0)
    np.testing.assert_allclose(
        state["levels"][0], [414.1814574903921, 3.690553892582855], rtol=1e-8, atol=0.0
    )
    assert np.mean((state["fitted"][0].to_numpy() - livestock) ** 2) == pytest.approx(
        195.4397924865488, rel=1e-8
    )
    np.testing.assert_allclose(result["pred"], expected, rtol=1e-8, atol=0.0)
