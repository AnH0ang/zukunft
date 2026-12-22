"""StatsForecast 2.1.1 ARCH and GARCH paths with the default seed of 1."""

import numpy as np
import polars as pl
import pytest

from zukunft import models

DEMAND = [0, 2, 4, 0, 2, 2, 0, 1, 0, 1, 2, 0, 0, 1, 2, 1, 0, 1, 1, 0, 0, 2, 1, 0, 0]


# These fits agree across both SciPy SLSQP implementations on arm64 and x86-64.
# Include solutions both inside the constraints and at the 1e-8 coefficient floor.
# fmt: off
@pytest.mark.parametrize(
    "model, y, params, fitted, mean, lower, upper",
    [
        (
            models.ARCH(p=1),
            [2, 1, 3, 7, 6],
            [1e-8, 0.95902017],
            [np.nan, 3.181429, -0.59909046, -1.5517091, -7.3552753],
            [9.5442871, -5.7178913, -2.9575013, -3.1076052, 2.6336643, -5.935982],
            [-34.70093, -117.67478, -43.139878, -13.857735, -9.235373, -14.460791],
            [53.789504, 106.239, 37.224876, 7.6425247, 14.502702, 2.5888274],
        ),
        (
            models.ARCH(p=2),
            DEMAND,
            [0.47013771, 0.32139086, 0.022980214],
            [
                np.nan, np.nan, 2.1523043, -1.4611008, -0.48344918, -1.4217143,
                1.1763249, -1.7254766, 1.5523222, -0.53453742, 0.28384236, -0.33257832,
                1.0961506, -1.4125682, -0.28684779, -0.51220259, 1.0656525, -0.77236956,
                -0.15340574, -0.79226845, 0.029643487, 0.39961651, -1.458352, 1.0759486, 0.63311824,
            ],
            [1.1137582, -0.57021781, -0.41019037, -0.78237416, 0.7087528, -1.8493383],
            [0.51125249, -1.6836418, -1.1831497, -1.4637568, -0.15082308, -2.6767702],
            [1.7162639, 0.54320619, 0.36276899, -0.10099156, 1.5683287, -1.0219064],
        ),
        (
            models.GARCH(p=1, q=1),
            DEMAND,
            [0.50758163, 0.28751565, 0.063445517],
            [
                np.nan, 1.2297474, -0.79622597, -1.2061886, -0.98249577, 1.1319457,
                -3.0587003, 1.3734655, -0.69533263, 0.23885808, -0.22727751, 1.9121476,
                -1.6170404, -0.23838607, -0.34984402, 1.4827217, -1.0455376, -0.12959806,
                -0.80021905, 0.038869133, 0.43667283, -0.8111781, 1.4890685, 0.85648932, 0.37765326,
            ],
            [1.197417, -0.59761468, -0.43258913, -0.83384603, 0.74736788, -1.9468],
            [0.5009987, -1.8206008, -1.2922694, -1.6078332, -0.20842437, -2.8637428],
            [1.8938353, 0.62537146, 0.4270911, -0.05985884, 1.7031601, -1.0298573],
        ),
        (
            models.GARCH(p=1, q=2),
            [0, 0, 4, 0, 2, 0, 0, 7, 0, 1],
            [0.81998558, 1e-8, 0.41306379, 0.50319627],
            [
                np.nan, 3.6466463, -1.4265782, -1.2501402, -2.5996961,
                2.1310679, -5.7670683, 4.4363712, -1.9629442, 0.83316733,
            ],
            [4.2924536, -1.6342292, -1.4252443, -2.9224729, 2.3776611, -6.3744881],
            [-4.6568771, -10.779676, -10.757021, -12.429901, -7.2960823, -16.205317],
            [13.241784, 7.511218, 7.9065326, 6.584955, 12.051405, 3.4563412],
        ),
    ],
    ids=["arch1", "arch2", "garch11", "garch12"],
)
# fmt: on
def test_volatility_path(model, y, params, fitted, mean, lower, upper) -> None:
    history = pl.DataFrame({"y": y}).with_row_index("t").with_columns(series=pl.lit(1))
    future = pl.DataFrame({"t": range(len(y), len(y) + len(mean))}).with_columns(series=pl.lit(1))
    state = model.fit_frame(history, ["series"], "t", "y")
    result = model.predict_frame(state, future, ["series"], "t", [0.1, 0.9])
    np.testing.assert_allclose(state["params"][0], params, rtol=1e-3)
    np.testing.assert_allclose(state["fitted"][0], fitted, rtol=1e-3)
    np.testing.assert_allclose(result["pred"], mean, rtol=1e-3)
    np.testing.assert_allclose(result["q0.1"], lower, rtol=1e-3)
    np.testing.assert_allclose(result["q0.9"], upper, rtol=1e-3)
