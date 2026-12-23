"""Lagged features and recursive LightGBM forecasts on the same Polars inputs."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk

LAGS = [1, 7, 14, 28]


@pytest.fixture(scope="module")
def expected_features(panel):
    y = pl.col("y")
    return panel.frame.select(
        "id",
        "time",
        *(y.shift(k).over("id").alias(f"lag{k}") for k in LAGS),
        y.shift(1).rolling_mean(7).over("id").alias("weekly_mean"),
    ).collect()


@pytest.mark.benchmark(group="lags")
def test_zukunft_lags(benchmark, panel, expected_features):
    features = [
        *zk.lags("y", *LAGS),
        zk.lag("y", 1).rolling_mean(7).alias("weekly_mean"),
    ]
    result = benchmark(lambda: panel.featurize(features).collect())
    assert_frame_equal(result.rename({f"y_lag{k}": f"lag{k}" for k in LAGS}), expected_features)


@pytest.mark.benchmark(group="lags")
def test_mlforecast_lags(benchmark, panel, expected_features):
    from mlforecast import MLForecast
    from mlforecast.lag_transforms import RollingMean

    frame = panel.frame.collect()
    fc = MLForecast(models=[], freq=panel.freq, lags=LAGS, lag_transforms={1: [RollingMean(7)]})
    result = benchmark(fc.preprocess, frame, id_col="id", time_col="time", dropna=False)
    features = result.drop("y").rename({"rolling_mean_lag1_window_size7": "weekly_mean"})
    assert_frame_equal(features.fill_nan(None), expected_features)


@pytest.fixture
def regressor():
    from lightgbm import LGBMRegressor

    return LGBMRegressor(n_estimators=100, random_state=82, n_jobs=1, verbosity=-1)


@pytest.mark.benchmark(group="lightgbm")
def test_zukunft_lightgbm(benchmark, daily, train, regressor, score):
    model = zk.models.Recursive(
        regressor, features=zk.lags("y", *LAGS), lookback=max(LAGS), dtype=float
    )
    fc = zk.Forecaster({"LightGBM": model})
    result = benchmark(fc.forecast, daily.panel.replace(frame=train), h=daily.h)
    score(result)


@pytest.mark.benchmark(group="lightgbm")
def test_mlforecast_lightgbm(benchmark, daily, train, regressor, score):
    from mlforecast import MLForecast

    fc = MLForecast(models=[regressor], freq=daily.panel.freq, lags=LAGS)

    def fit_predict():
        fc.fit(train, id_col="id", time_col="time", as_numpy=True)
        return fc.predict(h=daily.h)

    result = benchmark(fit_predict)
    score(result, "LGBMRegressor")
