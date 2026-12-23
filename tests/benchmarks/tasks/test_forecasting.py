"""Isolate model fitting, interval prediction and scoring on daily panels."""

import numpy as np
import pytest

import zukunft as zk


@pytest.fixture(scope="module")
def forecaster(daily):
    return zk.Forecaster(
        {"last": zk.models.Naive(), "weekly": zk.models.SeasonalNaive(season=daily.season)}
    )


@pytest.mark.benchmark(group="fit")
def test_fit(benchmark, daily, forecaster):
    fitted = benchmark(forecaster.fit, daily.train, h=daily.h)
    report = fitted.report()
    assert report.height == len(forecaster.models) * daily.test["id"].n_unique()
    assert (report["status"] == "fitted").all()


@pytest.mark.benchmark(group="predict")
def test_predict_intervals(benchmark, daily, forecaster):
    fitted = forecaster.fit(daily.train, h=daily.h, quantiles=zk.interval(0.8))
    result = benchmark(fitted.predict)
    assert result.height == len(forecaster.models) * daily.test.height
    lower, point, upper = result.select("q0.1", "pred", "q0.9").to_numpy().T
    assert np.isfinite([lower, point, upper]).all()
    assert (lower <= point).all() and (point <= upper).all()


@pytest.mark.benchmark(group="evaluate")
def test_evaluate(benchmark, daily, forecaster):
    cv = zk.splits.expanding(h=daily.h, folds=3)
    predictions = zk.backtest(forecaster, daily.panel, cv)
    metrics = [zk.metrics.mae(), zk.metrics.rmse(), zk.metrics.mase(daily.season)]
    scores = benchmark(zk.evaluate, predictions, metrics, by=["id", "model"], panel=daily.panel)
    assert scores.height == len(forecaster.models) * daily.test["id"].n_unique()
    assert np.isfinite(scores.select("mae", "rmse", "mase").to_numpy()).all()
