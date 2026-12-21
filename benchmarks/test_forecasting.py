"""Offline timings of the public API on two reproducible panel sizes."""

import pytest

import zukunft as zk


@pytest.fixture(scope="module", params=[pytest.param(4, id="small"), pytest.param(128, id="large")])
def data(request):
    return zk.datasets.synthetic(n_series=request.param, length=128, h=8, seed=82)


@pytest.mark.parametrize("model", ["SeasonalNaive", "AutoETS"])
def test_statistical(benchmark, data, model):
    fc = zk.Forecaster({model: getattr(zk.models, model)(season=data.season)})
    benchmark(fc.forecast, data.train, data.h)


def test_features(benchmark, data):
    features = [zk.lags("y", 1, 2, data.season), zk.lag("y", 1).rolling_mean(7).alias("rolling")]
    benchmark(lambda: data.train.featurize(features).collect())


def test_backtest(benchmark, data):
    fc = zk.Forecaster({"naive": zk.models.SeasonalNaive(season=data.season)})
    benchmark(zk.backtest, fc, data.panel, zk.splits.expanding(h=data.h, folds=2))


def test_tabular(benchmark, data):
    lgb = pytest.importorskip("lightgbm")
    estimator = lgb.LGBMRegressor(n_estimators=5, n_jobs=1, random_state=82, verbosity=-1)
    model = zk.models.Recursive(estimator, features=[zk.lags("y", 1, 2, data.season)])
    fc = zk.Forecaster({"recursive": model})
    benchmark(fc.forecast, data.train, data.h)


def test_neural(benchmark, data):
    pytest.importorskip("lightning")
    model = zk.models.NHITS(
        context=2 * data.h, hidden_size=64, n_layers=2, max_updates=2, device="cpu", seed=82
    )
    fc = zk.Forecaster({"nhits": model})
    benchmark.pedantic(fc.forecast, args=(data.train, data.h), rounds=5, warmup_rounds=1)
