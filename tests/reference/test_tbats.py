"""StatsForecast 2.1.1 Fourier state forecasts and model selection."""

import numpy as np
import polars as pl
import pytest

from zukunft import models


# The last six months of training in M3 monthly T1 are held back to exercise
# a lower interval that crosses the boundary of the Box-Cox inverse.
# Rows contain the mean and 80% interval, plus the seasonal component for TBATS.
# fmt: off
@pytest.mark.parametrize(
    "period, values, forecasts, selection, automatic",
    [
        pytest.param(
            4, [0, 0, 4, 0, 2, 0, 0, 7, 0, 1],
            [
                [2.9268056, 0.54700804, 5.3066032, 0.70228026],
                [3.8836357, 1.5033623, 6.2639091, 1.5299595],
                [1.7805469, -0.60019737, 4.1612912, -0.70228026],
                [1.0820187, -1.2991917, 3.463229, -1.5299595],
                [3.4434093, 1.0617378, 5.8250809, 0.70228026],
                [4.4002395, 2.0181116, 6.7823673, 1.5299595],
            ],
            (False, False, False, False, 0, 0),
            [
                [2.3055994, -0.13619978, 4.7473985],
                [3.1055994, 0.66367813, 5.5475206],
                [0.85380251, -1.5882408, 3.2958458],
                [0.05380251, -2.3883629, 2.4959679],
                [2.3055994, -0.13668809, 4.7478868],
                [3.1055994, 0.66318985, 5.5480089],
            ],
            id="intermittent",
        ),
        pytest.param(
            4, [1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 1, 0],
            [
                [0.59768747, -0.14991682, 1.3452918, 0.0046164715],
                [0.66098328, -0.086621407, 1.408588, 0.053993382],
                [0.61629233, -0.13149574, 1.3640804, -0.0046164715],
                [0.58083431, -0.16765328, 1.3293219, -0.053993382],
                [0.65336307, -0.096671387, 1.4033975, 0.0046164715],
                [0.71665888, -0.036095976, 1.4694137, 0.053993382],
            ],
            (False, False, False, True, 1, 0),
            [
                [1.001787, 0.56107735, 1.4424966],
                [0.27500911, -0.29783878, 0.84785699],
                [0.86208272, 0.21736099, 1.5068045],
                [0.28531714, -0.40514287, 0.97577714],
                [0.76770523, 0.049318591, 1.4860919],
                [0.467056, -0.27051535, 1.2046274],
            ],
            id="demand_1",
        ),
        pytest.param(
            12, [
                2640, 2640, 2160, 4200, 3360, 2400, 3600, 1920, 4200, 4560, 480, 3720, 5640,
                2880, 1800, 3120, 2400, 2520, 9000, 2640, 3120, 2880, 8760, 5160, 2160, 8280,
                4920, 3120, 6600, 4080, 5880, 1680, 6720, 2040, 6480, 1920, 3600, 2040, 2760,
                3840, 960, 2280, 1320, 2160,
            ],
            [
                [1052.0219, 165.3967, 2720.3587, 76.655557],
                [775.95207, 69.330776, 2262.1645, 44.438848],
                [532.19016, 12.596244, 1833.3536, 9.168072],
                [332.72778, -4.6383343, 1454.9184, -17.027129],
                [183.61388, -14.415525, 1140.3487, -27.932573],
                [83.616327, -24.085272, 892.98485, -24.574292],
            ],
            (True, True, True, False, 0, 0),
            [
                [1357.1229, 310.70605, 3077.967],
                [1066.1402, 175.27451, 2641.6402],
                [844.12622, 76.471406, 2354.2655],
                [676.97479, 11.965077, 2240.9528],
                [555.25143, -7.7545254, 2284.5006],
                [471.22893, -21.02778, 2458.4348],
            ],
            id="boxcox_boundary",
        ),
        pytest.param(
            4, [
                102.553, 100.5439, 98.0839, 103.8197, 106.122, 103.0436, 98.9804, 105.2826,
                105.6571, 104.3389, 103.3498, 105.0289, 110.3007, 106.8493, 104.0171, 107.1067,
                110.3707, 107.5115, 104.592, 110.8707, 112.7678, 109.9284, 109.4861, 110.6756,
                116.1097, 112.3397, 111.8324, 113.9187, 115.9111, 112.5928, 110.4271, 114.6798,
            ],
            [
                [118.42686, 117.12915, 119.72484, 3.1266766],
                [115.29359, 113.99626, 116.59119, -0.4620438],
                [113.08553, 111.78841, 114.38293, -3.1255767],
                [117.12876, 115.83054, 118.42725, 0.46214418],
                [120.24973, 118.95062, 121.54909, 3.1275662],
                [117.11556, 115.81684, 118.41454, -0.46217674],
            ],
            (True, True, False, False, 0, 0),
            [
                [118.42686, 117.12915, 119.72484],
                [115.29359, 113.99626, 116.59119],
                [113.08553, 111.78841, 114.38293],
                [117.12876, 115.83054, 118.42725],
                [120.24973, 118.95062, 121.54909],
                [117.11556, 115.81684, 118.41454],
            ],
            id="sales_12",
        ),
    ],
)
# fmt: on
def test_tbats(period, values, forecasts, selection, automatic):
    n = len(values)
    history = pl.DataFrame({"id": 1, "t": range(n), "y": values}, strict=False)
    future = pl.DataFrame({"id": 1, "t": range(n, n + 6)})
    fixed = models.TBATS(season=period)
    state = fixed.fit_frame(history, ["id"], "t", "y")
    result = fixed.predict_frame(state, future, ["id"], "t", [0.1, 0.9])
    parts = fixed.predict_frame(state, future, ["id"], "t", components=True)
    actual = result.select("pred", "q0.1", "q0.9").hstack(parts.select("seasonal"))
    np.testing.assert_allclose(actual, forecasts, rtol=1e-3)

    auto = models.AutoTBATS(season=period)
    state = auto.fit_frame(history, ["id"], "t", "y")
    boxcox, trend, damped, arma, p, q = selection
    assert state["levels"][0][:4].to_list() == [boxcox, trend, damped, arma]
    assert f"arma=({p},{q})" in state["selected"][0]
    result = auto.predict_frame(state, future, ["id"], "t", [0.1, 0.9])
    np.testing.assert_allclose(result.select("pred", "q0.1", "q0.9"), automatic, rtol=1e-3)


def test_seasonal_roundoff_on_large_values():
    history = pl.DataFrame({"id": 1, "t": range(20), "y": 1e9 + np.arange(20)})
    future = pl.DataFrame({"id": 1, "t": range(20, 28)})
    model = models.TBATS(season=4)
    state = model.fit_frame(history, ["id"], "t", "y")
    result = model.predict_frame(state, future, ["id"], "t", components=True)
    # Seasonal components subtract two inverse transforms at the billion scale.
    np.testing.assert_allclose(
        result["seasonal"], [0, -3.4570694e-6, 0, 0, 0, 0, 0, 0], atol=32 * np.spacing(1e9)
    )
