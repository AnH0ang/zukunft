"""One forecast origin and three expanding windows with weekly seasonality."""

import pytest

import zukunft as zk

FOLDS = 3


@pytest.fixture(params=["SeasonalNaive", "AutoTheta"])
def model(request):
    return request.param


@pytest.fixture
def measure(benchmark, model):
    # One AutoTheta backtest can exceed the entire time budget for a case.
    # Give both implementations the same number of measured fits.
    if model != "AutoTheta":
        return benchmark

    def repeat(target, *args, **kwargs):
        return benchmark.pedantic(target, args=args, kwargs=kwargs, warmup_rounds=1, rounds=5)

    return repeat


@pytest.fixture
def zukunft(daily, model):
    return zk.Forecaster({model: getattr(zk.models, model)(season=daily.season)})


@pytest.fixture
def statsforecast(daily, model):
    from statsforecast import StatsForecast, models

    spec = getattr(models, model)(season_length=daily.season)
    return StatsForecast(models=[spec], freq=daily.panel.freq, n_jobs=1)


@pytest.fixture(scope="module")
def backtest_actuals(daily):
    return daily.panel.frame.group_by("id").tail(FOLDS * daily.h).collect()


@pytest.mark.benchmark(group="forecast")
def test_zukunft_forecast(measure, daily, train, zukunft, score):
    history = daily.panel.replace(frame=train)
    result = measure(zukunft.forecast, history, h=daily.h)
    score(result)


@pytest.mark.benchmark(group="forecast")
def test_statsforecast_forecast(measure, daily, train, statsforecast, model, score):
    result = measure(statsforecast.forecast, df=train, h=daily.h, id_col="id", time_col="time")
    score(result, model)


@pytest.mark.benchmark(group="backtest")
def test_zukunft_backtest(measure, daily, zukunft, backtest_actuals, score):
    cv = zk.splits.expanding(h=daily.h, folds=FOLDS)
    result = measure(zk.backtest, zukunft, daily.panel, cv)
    score(result, actual=backtest_actuals)


@pytest.mark.benchmark(group="backtest")
def test_statsforecast_backtest(measure, daily, statsforecast, model, backtest_actuals, score):
    result = measure(
        statsforecast.cross_validation,
        df=daily.panel.frame.collect(),
        h=daily.h,
        n_windows=FOLDS,
        step_size=daily.h,
        id_col="id",
        time_col="time",
    )
    score(result, model, actual=backtest_actuals)
