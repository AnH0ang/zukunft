"""Multiple-resolution forecasts using independent statsmodels 0.15.0 components."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import MAPA


# Drop the leading partial block at each level. Use statsmodels STL on values
# or log values, followed by statsmodels Holt on the deseasonalized series
# with smoothing_level=0.3, smoothing_trend=1/3 and known initial states.
# Restore the latest seasonal cycle, repeat each prediction by its block size,
# divide block sums by that size, and combine the expanded forecasts.
@pytest.mark.parametrize(
    "aggregate, decomposition, combine, weights, expected",
    [
        (
            "mean",
            "additive",
            "weighted_mean",
            [1, 3, 2, 1],
            [
                33.414375199,
                33.582478644,
                32.727766827,
                32.385405444,
                29.814948861,
                29.637522335,
                30.640674340,
            ],
        ),
        (
            "sum",
            "multiplicative",
            "median",
            None,
            [
                33.707022148,
                34.214934193,
                33.301767910,
                32.961150985,
                29.873740236,
                29.632667583,
                30.548339362,
            ],
        ),
        (
            "mean",
            "multiplicative",
            "mean",
            None,
            [
                33.120016736,
                33.409199235,
                32.696078670,
                32.059228241,
                29.993440854,
                29.664278269,
                30.537538333,
            ],
        ),
    ],
)
def test_mapa_combines_stl_holt_forecasts(aggregate, decomposition, combine, weights, expected):
    t = np.arange(55)
    y = 20 + 0.2 * t + 3 * np.cos(np.pi * t / 4) + np.random.default_rng(42).normal(size=len(t))
    panel = zk.Panel(
        pl.DataFrame({"id": "a", "t": t, "y": y}).reverse(),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )
    holt = zk.models.Holt(alpha=0.3, beta=0.1, phi=1, initial_level=20, initial_trend=0.2)
    model = MAPA(
        season=8,
        aggregation_levels=[1, 2, 4, 5],
        base_forecaster=holt,
        agg_method=aggregate,
        decompose_type=decomposition,
        forecast_combine=combine,
        weights=weights,
    )
    fitted = zk.Forecaster({"m": model}).fit(panel, 7)

    result = fitted.predict()

    np.testing.assert_allclose(result["pred"], expected, rtol=0, atol=1e-8)
    np.testing.assert_allclose(fitted.predict(h=3)["pred"], expected[:3], rtol=0, atol=1e-8)
    assert fitted.insample()["t"].to_list() == list(range(3, 55))
