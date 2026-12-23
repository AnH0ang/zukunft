"""Numerical examples verified against sktime 1.3.0."""

from datetime import date

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models.statistical.curve_fit import CurveFit
from zukunft.models.statistical.forecast_known_values import ForecastKnownValues


def decay(t, amplitude, rate, baseline):
    return amplitude * np.exp(-rate * t) + baseline


def test_decay_matches_curve_fit_forecaster(tmp_path):
    times = pl.date_range(date(2020, 4, 3), date(2020, 4, 25), interval="2d", eager=True)
    data = pl.DataFrame({"id": "a", "t": times, "y": [29, 24, 21, 17, 15, 12, 11, 10, 8, 8, 7, 6]})
    panel = zk.Panel(data.reverse(), keys="id", time="t", target="y", freq="2d")
    # CurveFitForecaster(decay, ...) on a DatetimeIndex with freq="2D".
    model = CurveFit(
        decay,
        curve_fit_params={"p0": [25, 0.2, 5], "bounds": ([0, 0, 0], [40, 3, 15])},
        origin="first_index",
        normalise_index=True,
    )
    fit = zk.Forecaster({"decay": model}).fit(panel, 3)
    fit.save(tmp_path)
    np.testing.assert_allclose(
        zk.load(tmp_path).predict()["pred"], [5.753759108, 5.358190989, 5.036589702], atol=1e-6
    )
    assert fit.insample().height == 12


@pytest.mark.parametrize(
    "method, limit, expected",
    [
        (None, None, [10, 0, 0, 0, 20]),
        ("ffill", 1, [10, 10, 0, 0, 20]),
        ("backfill", 1, [10, 0, 0, 20, 20]),
        ("nearest", None, [10, 10, 20, 20, 20]),
    ],
)
def test_prescribed_schedule_matches_forecast_known_values(method, limit, expected):
    # ForecastKnownValues on the supplied 4 and 8 index entries, fh=[1, 2, 3, 4, 5].
    data = pl.DataFrame({"id": "a", "t": range(4), "y": range(4)})
    panel = zk.Panel(data, keys="id", time="t", target="y", freq="1i")
    schedule = pl.DataFrame({"id": "a", "t": [4, 8], "y": [10, 20]})
    model = ForecastKnownValues(schedule, method=method, limit=limit, fill_value=0)
    result = zk.Forecaster({"m": model}).forecast(panel, 5)
    assert result["pred"].to_list() == expected
