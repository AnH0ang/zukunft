"""Small production-like panels for cutoff, persistence, and strategy checks."""

from datetime import date

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def test_forecast_contract(tmp_path):
    p = zk.datasets.synthetic(n_series=3, h=4, length=50).train
    m = zk.models.SeasonalNaive(
        season="1w", transforms=[zk.transforms.log1p(), zk.transforms.scale("standard", by=p.keys)]
    )
    fc = zk.Forecaster({"a": m})
    f = fc.fit(p, "4d", zk.interval(0.9, 0.8))
    assert f.state["a.scale"].height == 3
    frame = f.predict()
    assert frame["step"].to_list() == [1, 2, 3, 4] * 3
    assert frame.columns[-4:] == ["q0.05", "q0.1", "q0.9", "q0.95"]
    assert_frame_equal(
        frame.select("pred"),
        zk.Forecaster({"a": m.replace(transforms=[])}).forecast(p, 4).select("pred"),
    )
    f.save(tmp_path)
    assert_frame_equal(frame, zk.load(tmp_path).predict())


def test_early_errors():
    for q in [[0], [1], [0.5, 0.50001], [0.3, float("nan")]]:
        with pytest.raises(ValueError, match="quantiles"):
            zk.Forecaster({"a": zk.models.Naive()}).fit(zk.datasets.air_passengers().train, 2, q)
    with pytest.raises(ValueError, match="member"):
        zk.Forecaster({"a": zk.models.Ensemble("b")})
    with pytest.raises(ValueError, match="diff"):
        zk.Forecaster({"a": zk.models.Naive(transforms=[zk.transforms.diff()])})


def test_combinations(tmp_path):
    sklearn = pytest.importorskip("sklearn.linear_model")
    forest = pytest.importorskip("sklearn.ensemble")
    p = zk.datasets.synthetic(n_series=3, length=45, h=2).train
    features = [zk.lag("y", 1), zk.lag("y", 7)]
    a = zk.models.Naive()
    b = zk.models.Direct(sklearn.Ridge(), features=features)
    fc = zk.Forecaster(
        {
            "a": a,
            "b": b,
            "c": zk.models.Stack("a", "b", meta=sklearn.Ridge(), cv=2),
            "d": zk.models.Residual(a, b),
            "e": zk.models.Bag(
                b.replace(estimator=forest.RandomForestRegressor(n_estimators=2)), seeds=2
            ),
            "f": zk.models.Hurdle(sklearn.LogisticRegression(), sklearn.Ridge(), features=features),
        }
    )
    f = fc.fit(p, 2)
    result = f.predict()
    assert result.height == 36
    f.save(tmp_path)
    assert_frame_equal(result, zk.load(tmp_path).predict())


def test_mask():
    p = zk.datasets.air_passengers().panel
    fc = zk.Forecaster(
        {"a": zk.models.Naive()},
        preprocessing=[zk.preprocessing.mask(date(1960, 11, 1), date(1960, 11, 1))],
    )
    bt = zk.backtest(fc, p, zk.splits.holdout(2))
    assert bt["actual"].to_list() == [None, 432]


def test_bootstrap():
    p = zk.datasets.synthetic(n_series=2, length=60, h=4).train
    fc = zk.Forecaster(
        {"a": zk.models.Naive()},
        uncertainty=zk.uncertainty.bootstrap(n=30),
        adjustments=[zk.adjustments.clip(lower=0), zk.adjustments.round()],
    )
    f = fc.fit(p, 4, [0.1, 0.9])
    assert f.predict().columns[-2:] == ["q0.1", "q0.9"]
    assert f.sample(3, errors="normal").height == 24


def test_missing():
    p = zk.datasets.synthetic(n_series=1, length=50, h=4).train
    p = p.replace(frame=p.frame.with_columns(pl.col("y").alias("price")), known="price")
    f = zk.Forecaster({"a": zk.models.Naive()}).fit(p, 4)
    assert f.missing().height == 4
    with pytest.raises(ValueError, match="known"):
        f.predict()


def test_variance_report():
    p = zk.datasets.synthetic(n_series=1, length=50, h=4).train
    p = p.replace(frame=p.frame.with_columns(pl.lit(1.0).alias("y")))
    f = zk.Forecaster(
        {"a": zk.models.Naive(transforms=[zk.transforms.scale("standard", by="id")])}
    ).fit(p, 4)
    assert "variance" in f.report()["reason"][0]


def test_latest_and_series():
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
