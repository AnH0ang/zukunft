"""Temporal aggregation, block alignment and input validation for MAPA."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.models import MAPA


def panel(y):
    frame = pl.DataFrame({"id": "A", "t": range(len(y)), "y": y}).reverse()
    return zk.Panel(frame, keys="id", time="t", target="y", freq="1i")


@pytest.mark.parametrize("aggregation", ["sum", "mean"])
def test_blocks_end_at_cutoff_and_expand_to_requested_length(aggregation):
    model = MAPA(
        season=1,
        aggregation_levels=[2, 3],
        base_forecaster=zk.models.PolynomialTrend(),
        agg_method=aggregation,
    )
    data = panel(range(1, 17)).as_of(10)
    fitted = zk.Forecaster({"m": model}).fit(data, 5)

    result = fitted.predict()

    # Future two-step blocks average 12.5, 14.5 and 16.5. Three-step blocks
    # average 13 and 16, starting on the same first date.
    np.testing.assert_allclose(result["pred"], [12.75, 12.75, 13.75, 15.25, 16.25])


def test_multiplicative_offset_is_undone_after_combination():
    data = panel([-3, 0, 1, 3, 5, 9])
    model = MAPA(season=1, aggregation_levels=[1, 2], base_forecaster=zk.models.Naive())
    pred = zk.Forecaster({"m": model}).forecast(data, 3)
    np.testing.assert_allclose(pred["pred"], [8, 8, 8])


def test_default_mapa_with_conformal_intervals_round_trips(tmp_path):
    t = np.arange(26)
    data = panel(10 + t + np.cos(t))
    fc = zk.Forecaster({"m": MAPA()}, uncertainty=zk.uncertainty.conformal(cv=4))
    fitted = fc.fit(data, 2, quantiles=[0.25, 0.75])

    pred = fitted.predict()

    assert pred["q0.25"].is_finite().all()
    assert (pred["q0.75"] >= pred["q0.25"]).all()
    fitted.save(tmp_path)
    assert_frame_equal(zk.load(tmp_path).predict(), pred)


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"aggregation_levels": [1, 1]}, "distinct"),
        ({"aggregation_levels": [1, 2.5]}, "positive integers"),
        ({"known": "x"}, "known"),
        ({"base_forecaster": zk.models.SeasonalNaive(season=4)}, "nonseasonal"),
        ({"weights": [1, 2, 3]}, "weighted_mean"),
        ({"forecast_combine": "weighted_mean", "weights": [1, 2]}, "weight per level"),
        ({"forecast_combine": "weighted_mean", "weights": [0, 0, 0]}, "positive total"),
    ],
)
def test_invalid_settings(settings, message):
    with pytest.raises(ValueError, match=message):
        MAPA().replace(**settings)


def test_too_few_observations_for_aggregation():
    with pytest.raises(ValueError, match="full block"):
        MAPA().fit(panel([1, 2, 3]), 1)


def test_multiplicative_needs_positive_data():
    with pytest.raises(ValueError, match="positive observation"):
        MAPA().fit(panel([0, -1, 0, 0]), 1)


def test_mapa_has_no_native_intervals():
    data = panel(range(1, 20))
    fit = MAPA().fit(data, 2)
    with pytest.raises(ValueError, match="conformal"):
        fit.predict(data, 2, quantiles=[0.9])
