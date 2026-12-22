"""Small production-like panels for cutoff, persistence, and strategy checks."""

from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def test_seasonal_forecast_with_multiple_intervals():
    train = zk.datasets.air_passengers().train
    p = train.replace(frame=train.frame.tail(48))
    model = zk.models.SeasonalNaive(
        season="1y", transforms=[zk.transforms.log1p(), zk.transforms.scale()]
    )
    fc = zk.Forecaster({"seasonal": model})

    forecast = fc.forecast(p, "2mo", zk.interval(0.9, 0.8))

    assert forecast["step"].to_list() == [1, 2]
    assert forecast["pred"].to_list() == pytest.approx([360, 342])
    assert forecast.columns[-4:] == ["q0.05", "q0.1", "q0.9", "q0.95"]


def test_fit_rejects_quantiles_that_round_to_the_same_column():
    fc = zk.Forecaster({"last": zk.models.Naive()})

    with pytest.raises(ValueError, match="quantiles"):
        fc.fit(zk.datasets.synthetic(1, 12, h=2).train, 2, [0.5, 0.50001])


def test_saved_stack_reproduces_forecast(tmp_path):
    sklearn = pytest.importorskip("sklearn.linear_model")
    p = zk.datasets.synthetic(2, length=30, h=2).train
    stack = zk.models.Stack("last", "mean", meta=sklearn.Ridge(), cv=2)
    fc = zk.Forecaster(
        {"last": zk.models.Naive(), "mean": zk.models.HistoricAverage(), "stack": stack}
    )
    fit = fc.fit(p, 2)

    fit.save(tmp_path)

    assert_frame_equal(zk.load(tmp_path).predict(), fit.predict())


def test_bag_reuses_its_seeds():
    forest = pytest.importorskip("sklearn.ensemble")
    p = zk.datasets.synthetic(2, length=30, h=2).train
    model = zk.models.Direct(
        forest.RandomForestRegressor(n_estimators=2), features=[zk.lag("y", 1)]
    )
    fc = zk.Forecaster({"bag": zk.models.Bag(model, seeds=2)})

    forecast = fc.forecast(p, 2)

    assert_frame_equal(forecast, fc.forecast(p, 2))


def test_backtest_masks_excluded_actuals():
    panel = zk.datasets.air_passengers().panel
    p = panel.replace(frame=panel.frame.tail(12))
    fc = zk.Forecaster(
        {"a": zk.models.Naive()},
        preprocessing=[zk.preprocessing.mask(date(1960, 11, 1), date(1960, 11, 1))],
    )
    bt = zk.backtest(fc, p, zk.splits.holdout(2))
    assert bt["actual"].to_list() == [None, 432]


def test_uneven_history_requires_a_cutoff():
    p = zk.Panel(
        pl.DataFrame({"id": [1, 1, 1, 2, 2], "t": [1, 2, 3, 1, 2], "y": [1, 2, 3, 4, 5]}),
        keys=["id"],
        time="t",
        target="y",
        freq="1i",
    )
    fc = zk.Forecaster({"a": zk.models.Naive()})
    with pytest.raises(ValueError, match="cutoff"):
        fc.fit(p, 1)
    assert fc.forecast(p.replace(cutoff="series"), 1)["t"].to_list() == [4, 3]
