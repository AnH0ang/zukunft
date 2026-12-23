"""STL component forecasts from sktime 1.3.0, STLForecaster(sp=4)."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        (
            {},
            [
                7.9282527047,
                10.2660321407,
                15.2563683604,
                12.2373741554,
                9.4609879735,
                11.7987674095,
            ],
        ),
        (
            {"robust": True},
            [
                7.6226523873,
                10.3144653662,
                15.3385588613,
                11.9967365345,
                9.1814749615,
                11.8732879404,
            ],
        ),
        (
            {"seasonal": 9, "inner_iter": 3, "outer_iter": 1},
            [
                7.8101036803,
                10.3435494929,
                15.3739768058,
                12.0353136222,
                9.3808409988,
                11.9142868113,
            ],
        ),
        (
            # NaiveForecaster mean, seasonal mean with sp=4, and last.
            {
                "forecaster_trend": zk.models.HistoricAverage(),
                "forecaster_seasonal": zk.models.SeasonalAverage(season=4),
                "forecaster_resid": zk.models.Naive(),
            },
            [5.3346088011, 6.4269408594, 9.6261447321, 6.9309034515, 5.3346088011, 6.4269408594],
        ),
    ],
)
def test_stl_component_forecasts_match_sktime(kwargs, expected):
    y = [2, 3, 5, 4, 3, 4, 7, 6, 4, 6, 10, 5, 9, 8, 12, 10, 5, 9, 14, 11]
    rows = pl.DataFrame({"id": "a", "t": range(26), "y": y + [1000] * 6}).reverse()
    panel = zk.Panel(rows, keys="id", time="t", target="y", freq="1i").as_of(19)
    model = zk.models.STLForecaster(4, **kwargs)
    fitted = zk.Forecaster({"stl": model}).fit(panel, 6)

    np.testing.assert_allclose(fitted.predict()["pred"], expected, rtol=1e-10)
    assert fitted.insample()["t"].max() == 19
