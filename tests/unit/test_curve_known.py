"""Time coordinate conversions and explicit schedule boundaries."""

from datetime import date, datetime

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.models.statistical.curve_fit import CurveFit
from zukunft.models.statistical.forecast_known_values import ForecastKnownValues


def slope(t, coefficient):
    return coefficient * t


def constant(t, value):
    return value


@pytest.mark.parametrize(
    "times, freq, origin, normalize, axis",
    [
        (range(10, 26, 2), "2i", "unix_zero", False, np.arange(10, 30, 2)),
        (
            pl.datetime_range(
                datetime(1970, 1, 1), datetime(1970, 1, 2, 18), interval="6h", eager=True
            ),
            "6h",
            "unix_zero",
            False,
            np.arange(10) / 4,
        ),
        (
            pl.Series(range(1700000000000000001, 1700000000000000009), dtype=pl.Datetime("ns")),
            "1ns",
            "first_index",
            True,
            np.arange(10),
        ),
    ],
)
def test_index_translation(times, freq, origin, normalize, axis):
    data = pl.DataFrame({"id": "a", "t": times, "y": axis[:8] * 2.5})
    panel = zk.Panel(data, keys="id", time="t", target="y", freq=freq)
    model = CurveFit(slope, origin=origin, normalise_index=normalize)
    result = zk.Forecaster({"m": model}).forecast(panel, 2)
    np.testing.assert_allclose(result["pred"], axis[8:] * 2.5)


def test_separate_curve_per_series_and_cutoff_masking():
    data = pl.DataFrame(
        {
            "id": ["a"] * 6 + ["b"] * 6,
            "t": list(range(6)) * 2,
            "y": [1, 2, 3, 4, 999, 999, 5, 6, 7, 8, 999, 999],
        }
    )
    panel = zk.Panel(data.reverse(), keys="id", time="t", target="y", freq="1i").as_of(3)
    model = CurveFit(constant, curve_fit_params={"p0": [0.0]})
    output = zk.Forecaster({"m": model}).forecast(panel, 2)
    np.testing.assert_allclose(output["pred"], [2.5, 2.5, 6.5, 6.5])
    with pytest.raises(ValueError, match="native quantiles"):
        zk.Forecaster({"m": model}).forecast(panel, 2, quantiles=[0.1])


def test_nonfinite_extrapolation_is_reported():
    def invalid(x, a):
        return np.where(x < 4, x * a, np.nan)

    data = pl.DataFrame({"id": "a", "t": range(4), "y": range(4)})
    panel = zk.Panel(data, keys="id", time="t", target="y", freq="1i")
    with pytest.raises(ValueError, match="finite value"):
        zk.Forecaster({"m": CurveFit(invalid)}).forecast(panel, 2)


def test_explicit_values_remain_keyed_after_updates_and_save(tmp_path):
    data = pl.DataFrame({"id": ["a"] * 5 + ["b"] * 5, "t": list(range(5)) * 2, "y": range(10)})
    panel = zk.Panel(data.reverse(), keys="id", time="t", target="y", freq="1i")
    schedule = data.filter(pl.col("t") >= 2).with_columns(expert=pl.col("y") + 100).reverse()
    model = ForecastKnownValues(schedule.lazy(), value="expert")
    spec = zk.Forecaster({"m": model})
    fitted = spec.fit(panel.as_of(2), 2)
    result = fitted.predict()
    assert result["pred"].to_list() == [103, 104, 108, 109]
    assert fitted.insample()["pred"].to_list() == [102, 107]
    assert fitted.sample(3).height == 12
    fitted.save(tmp_path)
    loaded = zk.load(tmp_path)
    assert_frame_equal(
        loaded.predict(data=panel.as_of(3), h=1),
        result.filter(t=4).with_columns(
            cutoff=pl.lit(3, dtype=result.schema["cutoff"]), step=pl.lit(1, dtype=pl.UInt32)
        ),
    )
    with pytest.raises(ValueError, match="missing a forecast"):
        loaded.predict(h=3)
    with pytest.raises(ValueError, match="point forecasts"):
        loaded.components()


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"method": "other"}, "method"),
        ({"limit": 1}, "directional"),
        ({"fill_value": np.nan}, "finite"),
        ({"value": "missing"}, "forecast column"),
        ({"y_known": pl.DataFrame({"id": "a", "t": 4, "y": "abc"})}, "numeric"),
        ({"y_known": pl.DataFrame({"id": "a", "t": 4, "y": np.nan})}, "finite"),
        ({"y_known": pl.DataFrame({"id": "a", "t": date(2020, 1, 1), "y": 3})}, "time type"),
        ({"y_known": pl.DataFrame({"id": "a", "t": [4, 4], "y": [3, 4]})}, "unique"),
    ],
)
def test_invalid_schedule(changes, message):
    data = pl.DataFrame({"id": "a", "t": range(4), "y": range(4)})
    model = ForecastKnownValues(data)
    with pytest.raises(ValueError, match=message):
        model.replace(**changes).fit_frame(data, ["id"], "t", "y")


def test_common_nanosecond_cutoff_and_distinct_series_endings():
    start = 1_700_000_000_000_000_001
    times = pl.Series([start, start + 1000, start, start + 1000], dtype=pl.Datetime("ns", "UTC"))
    data = pl.DataFrame({"id": ["a", "a", "b", "b"], "t": times, "y": range(4)})
    panel = zk.Panel(data, keys="id", time="t", target="y", freq="1us")
    fc = zk.Forecaster({"m": zk.models.Naive()})
    result = fc.forecast(panel, 1)
    assert result["cutoff"].to_physical().to_list() == [start + 1000, start + 1000]
    assert result["t"].to_physical().to_list() == [start + 2000, start + 2000]
    assert result["pred"].to_list() == [1, 3]
    unequal = panel.replace(frame=data.head(3))
    with pytest.raises(ValueError, match="Series end apart"):
        fc.fit(unequal, 1)
    result = fc.forecast(unequal.replace(cutoff="series"), 1)
    assert result["t"].to_physical().to_list() == [start + 2000, start + 1000]
