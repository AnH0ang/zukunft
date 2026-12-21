"""Time public operations on seeded synthetic series without optional dependencies."""

import pytest

from benchmarks.runners.common import accuracy, load
from benchmarks.runners.zukunft import prepare
from benchmarks.suites import Cell


@pytest.mark.parametrize("model", ["SeasonalNaive", "AutoTheta"])
@pytest.mark.parametrize("phase", ["fit", "predict"])
def test_statistical(benchmark, model, phase):
    cell = Cell("statistical", model, "zukunft", "synthetic")
    data = load(cell)
    fit, predict = prepare(cell, data)
    assert predict is not None
    if phase == "fit":
        result = predict(benchmark(fit))
    else:
        result = benchmark(predict, fit())
    assert accuracy(data, result, cell)["mase"] is not None


def test_lag_features(benchmark):
    cell = Cell("features", "lags", "zukunft", "synthetic")
    data = load(cell)
    featurize, _ = prepare(cell, data)
    result = benchmark(featurize)
    assert result.height == data.train.height
    assert "rolling_mean_7" in result


def test_backtest(benchmark):
    cell = Cell("backtest", "SeasonalNaive", "zukunft", "synthetic")
    data = load(cell)
    backtest, _ = prepare(cell, data)
    result = benchmark(backtest)
    assert accuracy(data, result, cell)["mase"] is not None
