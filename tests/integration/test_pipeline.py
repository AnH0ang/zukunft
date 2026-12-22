"""Small production-like panels for cutoff, persistence, and strategy checks."""

from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture(scope="module")
def air_passengers():
    return zk.datasets.air_passengers()


def test_seasonal_forecast_with_multiple_intervals(air_passengers):
    train = air_passengers.train
    panel = train.replace(frame=train.frame.tail(48))
    model = zk.models.SeasonalNaive(
        season="1y", transforms=[zk.transforms.log1p(), zk.transforms.scale()]
    )
    fc = zk.Forecaster({"seasonal": model})

    forecast = fc.forecast(panel, "2mo", zk.interval(0.9, 0.8))

    assert forecast["step"].to_list() == [1, 2]
    assert forecast["pred"].to_list() == pytest.approx([360, 342])
    assert forecast.columns[-4:] == ["q0.05", "q0.1", "q0.9", "q0.95"]


def test_fit_rejects_quantiles_that_round_to_the_same_column(single_series, naive_forecaster):
    with pytest.raises(ValueError, match="quantiles"):
        naive_forecaster.fit(single_series.train, single_series.h, [0.5, 0.50001])


def test_saved_stack_reproduces_forecast(two_series, tmp_path):
    sklearn = pytest.importorskip("sklearn.linear_model")
    stack = zk.models.Stack("last", "mean", meta=sklearn.Ridge(), cv=2)
    fc = zk.Forecaster(
        {"last": zk.models.Naive(), "mean": zk.models.HistoricAverage(), "stack": stack}
    )
    fit = fc.fit(two_series.train, two_series.h)

    fit.save(tmp_path)

    assert_frame_equal(zk.load(tmp_path).predict(), fit.predict())


def test_bag_reuses_its_seeds(two_series):
    forest = pytest.importorskip("sklearn.ensemble")
    train, h = two_series.train, two_series.h
    model = zk.models.Direct(
        forest.RandomForestRegressor(n_estimators=2), features=[zk.lag("y", 1)]
    )
    fc = zk.Forecaster({"bag": zk.models.Bag(model, seeds=2)})

    forecast = fc.forecast(train, h)

    assert_frame_equal(forecast, fc.forecast(train, h))


def test_backtest_masks_excluded_actuals(air_passengers, naive_forecaster):
    panel = air_passengers.panel.replace(frame=air_passengers.panel.frame.tail(12))
    november = date(1960, 11, 1)
    fc = naive_forecaster.replace(preprocessing=[zk.preprocessing.mask(november, november)])

    bt = zk.backtest(fc, panel, zk.splits.holdout(2))

    assert bt["actual"].to_list() == [None, 432]


def test_uneven_history_requires_a_cutoff(naive_forecaster):
    panel = zk.Panel(
        pl.DataFrame({"id": [1, 1, 1, 2, 2], "t": [1, 2, 3, 1, 2], "y": [1, 2, 3, 4, 5]}),
        keys=["id"],
        time="t",
        target="y",
        freq="1i",
    )

    with pytest.raises(ValueError, match="cutoff"):
        naive_forecaster.fit(panel, 1)

    pred = naive_forecaster.forecast(panel.replace(cutoff="series"), 1)
    assert pred["t"].to_list() == [4, 3]
