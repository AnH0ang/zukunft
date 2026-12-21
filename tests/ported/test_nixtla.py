"""Rewritten Nixtla regression cases for the Polars panel interface.

Nixtla/statsforecast tests/test_models.py at 264166ec0ddbfd481ee8e0b71e5ca42d2c0676fc.
Nixtla/mlforecast tests/test_core.py at a1609efddf8cf1a83510a50cd5487b66f32271c6.
"""

import polars as pl
from polars.testing import assert_frame_equal

import zukunft as zk


def test_seasonal_naive_air_passengers():
    p = zk.datasets.air_passengers().panel
    fc = zk.Forecaster({"year": zk.models.SeasonalNaive(season=12)})
    q = zk.interval(0.8, 0.95)
    fit = fc.fit(p, 12, q)
    assert_frame_equal(fit.predict(), fc.forecast(p, 12, q))
    assert fit.insample()["pred"].tail(3).to_list() == [407.0, 362.0, 405.0]


def test_unsorted_df():
    p = zk.datasets.synthetic(n_series=5, length=50).panel
    shuffled = p.replace(frame=p.frame.collect().sample(fraction=1, shuffle=True, seed=13))
    assert not shuffled.frame.collect().equals(p.frame.collect())
    features = [
        zk.lags("y", 1, 7),
        zk.lag("y", 1).rolling_mean(7).alias("week"),
        pl.col("time").dt.weekday().alias("weekday"),
    ]
    assert_frame_equal(p.featurize(features).collect(), shuffled.featurize(features).collect())
