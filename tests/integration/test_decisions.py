import polars as pl
import pytest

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


def test_doubling_price_doubles_the_forecast():
    fit = zk.Forecaster({"price": zk.models.Direct(Price())}).fit(data().as_of(9), 2)
    scenarios = {"base": {}, **zk.scenarios.sweep("price", [2])}

    pred = zk.scenarios.predict(fit, scenarios)
    changes = zk.scenarios.compare(pred.lazy()).collect().filter(pl.col("scenario") != "base")

    assert changes["ratio"].to_list() == [2] * 4
    assert zk.scenarios.check(fit, scenarios)["outside_share"].item() == 1


def test_counterfactual_replaces_future_prices():
    fc = zk.Forecaster({"price": zk.models.Direct(Price())})

    result = zk.scenarios.counterfactual(fc, data(), 9, {"price": 2})

    assert result["pred"].to_list() == [2] * 4


def test_invalid_scenarios():
    fit = zk.Forecaster({"price": zk.models.Direct(Price())}).fit(data().as_of(9), 2)

    with pytest.raises(ValueError, match="known"):
        zk.scenarios.predict(fit, {"bad": {"y": 2}})
    with pytest.raises(ValueError, match="named scenario"):
        zk.scenarios.predict(fit, {})
    with pytest.raises(ValueError, match="fitted models"):
        zk.scenarios.predict(fit, {"base": {}}, models=["unknown"])


def test_scenario_support_for_nested_ensembles():
    p = data()
    p = p.replace(frame=p.frame.with_columns(promo=pl.lit("sale")), known=["price", "promo"])
    fc = zk.Forecaster(
        {
            "combined": zk.models.Ensemble("blend", "last"),
            "blend": zk.models.Ensemble("last", "price"),
            "price": zk.models.Direct(Price()),
            "last": zk.models.Naive(),
        }
    )
    fitted = fc.fit(p.as_of(9), 2)
    edits = {"base": {}, "update": {"price": pl.col("price") - 1, "promo": "special"}}
    checks = zk.scenarios.check(fitted, edits, models=["combined"])
    assert checks.rows() == [("update", "price", 0.5), ("update", "promo", 1.0)]


def test_routed():
    a = zk.Forecaster({"a": zk.models.Constant(0)})
    b = zk.Forecaster({"b": zk.models.Naive()})
    fc = zk.Routed((pl.col("zero_share") > 0.5, a), default=b)
    bt = zk.backtest(fc, data(), zk.splits.holdout(1))
    assert bt["model"].to_list() == ["a", "b"]
    assert bt["pred"].to_list() == [0, 10]


def test_routes_keep_first_match_and_pass_nulls_to_the_next_rule():
    first = zk.Forecaster({"first": zk.models.Constant(1)})
    second = zk.Forecaster({"second": zk.models.Constant(2)})
    default = zk.Forecaster({"default": zk.models.Constant(3)})
    routed = zk.Routed(
        (pl.when(pl.col("id") == "a").then(True), first),
        (pl.lit(True), second),
        default=default,
    )
    assert routed.forecast(data().as_of(9), 1)["model"].to_list() == ["first", "second"]


def test_tuned_refits_the_winner_on_all_history():
    pytest.importorskip("optuna")
    tuned = zk.Tuned(lambda _: zk.Forecaster({"last": zk.models.Naive()}), 1, zk.metrics.mae(), 1)

    forecast = tuned.fit(data().as_of(9), 2).predict()

    assert forecast["pred"].to_list() == [0, 0, 9, 9]


def test_objective_requires_a_metric():
    with pytest.raises(TypeError, match="Metric"):
        zk.objective(lambda _: zk.Forecaster({"last": zk.models.Naive()}), data(), 1, [])


def test_leakage_check_detects_future_targets():
    p = data()
    f = zk.Forecaster({"a": zk.models.Direct(Price(), features=[zk.lag("y", 1)])})
    zk.testing.check_leakage(f, p, h=2)
    bad = f.replace(
        models={"a": zk.models.Direct(Price(), features=[zk.lag("y", 1).shift(-1).alias("leak")])}
    )
    with pytest.raises(AssertionError, match="leakage"):
        zk.testing.check_leakage(bad, p, h=2)


def test_scenario_paths_use_the_same_residual_draws():
    p = data().as_of(9)
    f = zk.Forecaster({"a": zk.models.Direct(Price())}).fit(p, 2)
    s = {"base": {}, "double": {"price": 2 * pl.col("price")}}
    paths = zk.scenarios.sample(f, s, 8, seed=10)
    comp = zk.scenarios.compare(paths).filter(pl.col("scenario") == "double")
    assert comp.filter(pl.col("t") == 10)["delta"].to_list() == [11] * 16
    assert comp.filter(pl.col("t") == 11)["delta"].to_list() == [12] * 16
