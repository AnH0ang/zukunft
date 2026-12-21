import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


class Price:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, 0]


def data():
    return zk.Panel(
        pl.DataFrame(
            {
                "id": ["a"] * 12 + ["b"] * 12,
                "t": list(range(12)) * 2,
                "y": [0, 0, 1, 0] * 3 + list(range(12)),
                "price": list(range(1, 13)) * 2,
            }
        ),
        keys="id",
        time="t",
        target="y",
        freq="1i",
        known="price",
    )


def test_scenario():
    p = data()
    fc = zk.Forecaster({"a": zk.models.Direct(Price())})
    f = fc.fit(p.as_of(9), 2)
    s = {"base": {}, **zk.scenarios.sweep("price", [2])}
    pred = zk.scenarios.predict(f, s)
    assert_frame_equal(pred.filter(pl.col("scenario") == "base").drop("scenario"), f.predict())
    assert (
        zk.scenarios.compare(pred.lazy())
        .collect()
        .filter(pl.col("scenario") != "base")["ratio"]
        .to_list()
        == [2] * 4
    )
    assert zk.scenarios.check(f, s)["outside_share"].item() == 1
    assert zk.scenarios.counterfactual(fc, p, 9, {"price": 2}).height == 4
    with pytest.raises(ValueError, match="known"):
        zk.scenarios.predict(f, {"x": {"y": 2}})


def test_routed():
    a = zk.Forecaster({"a": zk.models.Constant(0)})
    b = zk.Forecaster({"b": zk.models.Naive()})
    fc = zk.Routed((pl.col("zero_share") > 0.5, a), default=b)
    bt = zk.backtest(fc, data(), zk.splits.holdout(1))
    assert bt["model"].to_list() == ["a", "b"]
    assert bt["pred"].to_list() == [0, 10]


def test_tune():
    pytest.importorskip("optuna")

    def build(t):
        return zk.Forecaster({"avg": zk.models.WindowAverage(window=t.suggest_int("window", 1, 4))})

    cv = zk.splits.expanding(2, 2)
    study = zk.tune(build, data(), cv, metric=zk.metrics.mae(), n_trials=2)
    assert len(study.trials) == 2
    assert len(study.best.forecast(data().as_of(9), 2)) == 4
    assert len(zk.backtest(zk.Tuned(build, 1, zk.metrics.mae(), 2), data(), cv)) == 8


def test_leakage_and_input():
    p = data()
    f = zk.Forecaster({"a": zk.models.Direct(Price(), features=[zk.lag("y", 1)])})
    zk.testing.check_leakage(f, p, h=2)
    bad = f.replace(
        models={"a": zk.models.Direct(Price(), features=[zk.lag("y", 1).shift(-1).alias("leak")])}
    )
    with pytest.raises(AssertionError, match="leakage"):
        zk.testing.check_leakage(bad, p, h=2)
    zk.testing.check_model(zk.models.Naive())


def test_scenario_paths_use_the_same_residual_draws():
    p = data().as_of(9)
    f = zk.Forecaster({"a": zk.models.Direct(Price())}).fit(p, 2)
    s = {"base": {}, "double": {"price": 2 * pl.col("price")}}
    paths = zk.scenarios.sample(f, s, 8, seed=10)
    assert paths.height == 64
    comp = zk.scenarios.compare(paths).filter(pl.col("scenario") == "double")
    assert comp.filter(pl.col("t") == 10)["delta"].to_list() == [11] * 16
    assert comp.filter(pl.col("t") == 11)["delta"].to_list() == [12] * 16
    assert "a.paths" in f.state
    assert_frame_equal(f.sample(3, seed=4), f.sample(3, seed=4))


def test_unused_scenario_models_are_not_run():
    class Explosive:
        capabilities = zk.Capabilities(local=True)

        def fit(self, y, X, **kwargs):
            return {"x": 1}

        def predict(self, state, X, **kwargs):
            raise AssertionError("not selected")

    p = data().as_of(9)
    f = zk.Forecaster({"a": zk.models.Direct(Price()), "b": Explosive()}).fit(p, 2)
    assert zk.scenarios.predict(f, {"base": {}}, models=["a"]).height == 4
