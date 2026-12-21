"""Accuracy checks for the optional competition comparisons."""

import numpy as np
import polars as pl
import pytest

from benchmarks import engines
from benchmarks.data import Data, accuracy, naive2


def example(folds=1) -> Data:
    t = np.arange(-15, 3)
    frame = pl.DataFrame(
        {"unique_id": np.ones_like(t), "ds": t, "y": t.astype(float) + 16, "calendar": t % 2}
    )
    return Data(frame, h=2, season=1, folds=folds, m4=True)


def test_seasonal_naive_scores():
    data = example()
    pred = engines.zukunft(data, "SeasonalNaive", "statistical")()
    metrics = accuracy(data, pred)
    assert metrics["mase"] == 1.5
    assert metrics["owa"] == 1
    assert metrics["smape"] == pytest.approx(100 * (1 / 33 + 2 / 34))
    for invalid in [pl.concat([pred, pred]), pred.head(1), pred.with_columns(pred=float("nan"))]:
        with pytest.raises(ValueError, match="finite"):
            accuracy(data, invalid)


def test_backtest_scores():
    data = example(folds=5)
    result = engines.zukunft(data, "SeasonalNaive", "backtest")()
    assert len(result) == 10
    scores = accuracy(data, result)
    assert scores["mase"] == 1.5
    assert scores["owa"] == 1


def test_seasonal_naive2():
    y = np.tile([3.0, 6.0, 9.0, 12.0], 50)
    np.testing.assert_allclose(naive2(y, 4, 8), y[:8])


def test_nonseasonal_mstl_on_short_histories():
    pytest.importorskip("statsforecast")
    pytest.importorskip("supersmoother")
    data = example()
    reference = engines.statsforecast(data, "MSTL", "statistical")()
    predicted = engines.zukunft(data, "MSTL", "statistical")()
    np.testing.assert_allclose(predicted["pred"], reference["pred"], rtol=1e-3)
