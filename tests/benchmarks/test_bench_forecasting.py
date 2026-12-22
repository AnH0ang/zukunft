"""CodSpeed benchmarks for the core forecasting, feature and evaluation paths.

Run them with ``just bench-codspeed``. Without ``--codspeed``, pytest runs each
benchmark once as a regular test.
"""

import polars as pl
import pytest

import zukunft as zk

pytestmark = pytest.mark.benchmark

H = 14

# Automatic models search many candidates per series, so they get fewer and
# shorter series to keep CPU simulation runs short.
SERIES = {"SeasonalNaive": 20, "AutoTheta": 8, "AutoETS": 1, "AutoARIMA": 2}
LENGTH = {"SeasonalNaive": 365, "AutoTheta": 180, "AutoETS": 120, "AutoARIMA": 120}


def daily_panel(n_series, length):
    data = zk.datasets.synthetic(n_series=n_series, length=length, h=H, seed=82)
    train = data.panel.replace(frame=data.train.frame.drop_nulls("y").collect())
    return data, train


@pytest.fixture(scope="module")
def daily():
    return zk.datasets.synthetic(n_series=20, length=365, h=H, seed=82)


@pytest.fixture(scope="module")
def train(daily):
    return daily.panel.replace(frame=daily.train.frame.drop_nulls("y").collect())


@pytest.mark.parametrize("model", list(SERIES))
def test_forecast(benchmark, model):
    data, train = daily_panel(SERIES[model], LENGTH[model])
    fc = zk.Forecaster({model: getattr(zk.models, model)(season=data.season)})
    pred = benchmark(fc.forecast, train, h=H)
    assert pred.height == SERIES[model] * H


def test_forecast_intervals(benchmark):
    data, train = daily_panel(1, 120)
    fc = zk.Forecaster({"AutoETS": zk.models.AutoETS(season=data.season)})
    pred = benchmark(fc.forecast, train, h=H, quantiles=zk.interval(0.8, 0.95))
    assert pred.height == H


def test_backtest(benchmark):
    data, _ = daily_panel(4, 180)
    fc = zk.Forecaster({"AutoTheta": zk.models.AutoTheta(season=data.season)})
    splits = zk.splits.expanding(h=H, folds=3)
    pred = benchmark(zk.backtest, fc, data.panel, splits)
    assert pred.height == 3 * 4 * H


def test_evaluate(benchmark, daily, train):
    fc = zk.Forecaster({"SeasonalNaive": zk.models.SeasonalNaive(season=daily.season)})
    pred = zk.with_actual(fc.forecast(train, h=H), daily.panel)
    metrics = [zk.metrics.mae(), zk.metrics.rmse(), zk.metrics.mase(season=daily.season)]
    scores = benchmark(zk.evaluate, pred, metrics, panel=daily.panel)
    assert scores.height > 0


@pytest.fixture(scope="module")
def large_panel():
    return zk.datasets.synthetic(n_series=200, length=365, seed=82).panel


def test_featurize_lags(benchmark, large_panel):
    features = [
        *zk.lags("y", 1, 7, 14, 28),
        zk.lag("y", 1).rolling_mean(7).alias("weekly_mean"),
    ]
    frame = benchmark(lambda: large_panel.featurize(features).collect())
    assert frame.height == 200 * 365


def test_ts_minimal(benchmark, large_panel):
    frame = large_panel.frame.select("id", "y").collect()
    features = zk.ts.minimal("y")
    summary = benchmark(lambda: frame.group_by("id").agg(features))
    assert isinstance(summary, pl.DataFrame)
    assert summary.height == 200
