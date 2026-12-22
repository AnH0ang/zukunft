"""Fit and forecast daily series with a weekly seasonal cycle."""

import pytest

import zukunft as zk


@pytest.fixture(params=[10, 100], ids=["10-series", "100-series"])
def data(request) -> zk.datasets.Dataset:
    return zk.datasets.synthetic(n_series=request.param, length=365, h=14, seed=82)


@pytest.fixture(params=["SeasonalNaive", "AutoTheta"])
def forecaster(request, data, library):
    model = request.param
    if library == "zukunft":
        return zk.Forecaster({model: getattr(zk.models, model)(season=data.season)})

    from statsforecast import StatsForecast, models

    spec = getattr(models, model)(season_length=data.season)
    return StatsForecast(models=[spec], freq=data.panel.freq, n_jobs=1)


@pytest.mark.parametrize("library", ["zukunft", "StatsForecast"])
def test_forecast(benchmark, data, library, forecaster):
    train = data.train.frame.drop_nulls("y").collect()
    if library == "zukunft":
        result = benchmark(forecaster.forecast, data.panel.replace(frame=train), h=data.h)
    else:
        result = benchmark(forecaster.forecast, df=train, h=data.h, id_col="id", time_col="time")

    assert len(result) == len(data.test)


@pytest.mark.parametrize("library", ["zukunft", "StatsForecast"])
def test_backtest(benchmark, data, library, forecaster):
    if library == "zukunft":
        splits = zk.splits.expanding(h=data.h, folds=3)
        result = benchmark(zk.backtest, forecaster, data.panel, splits)
    else:
        result = benchmark(
            forecaster.cross_validation,
            df=data.panel.frame.collect(),
            h=data.h,
            n_windows=3,
            step_size=data.h,
            id_col="id",
            time_col="time",
        )

    assert len(result) == 3 * len(data.test)


@pytest.mark.parametrize("library", ["zukunft", "MLForecast"])
def test_lightgbm(benchmark, data, library):
    from lightgbm import LGBMRegressor

    train = data.train.frame.drop_nulls("y").collect()
    regressor = LGBMRegressor(n_estimators=100, random_state=82, n_jobs=1, verbosity=-1)
    lags = [1, 7, 14, 28]
    if library == "zukunft":
        model = zk.models.Recursive(
            regressor, features=zk.lags("y", *lags), lookback=max(lags), dtype=float
        )
        fc = zk.Forecaster({"LightGBM": model})
        result = benchmark(fc.forecast, data.panel.replace(frame=train), h=data.h)
    else:
        from mlforecast import MLForecast

        fc = MLForecast(models=[regressor], freq=data.panel.freq, lags=lags)

        def forecast():
            fc.fit(train, id_col="id", time_col="time", as_numpy=True)
            return fc.predict(h=data.h)

        result = benchmark(forecast)

    assert len(result) == len(data.test)
