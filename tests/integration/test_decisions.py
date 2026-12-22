from contextlib import nullcontext as does_not_raise

import polars as pl
import pytest

import zukunft as zk


class Price:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, 0]


@pytest.fixture
def panel():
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


@pytest.fixture
def price_forecaster():
    return zk.Forecaster({"price": zk.models.Direct(Price())})


@pytest.fixture
def price_fit(panel, price_forecaster):
    return price_forecaster.fit(panel.as_of(9), 2)


def test_doubling_price_doubles_the_forecast(price_fit):
    scenarios = {"base": {}, **zk.scenarios.sweep("price", [2])}

    pred = zk.scenarios.predict(price_fit, scenarios)
    changes = zk.scenarios.compare(pred.lazy()).collect().filter(pl.col("scenario") != "base")

    assert changes["ratio"].to_list() == [2] * 4
    assert zk.scenarios.check(price_fit, scenarios)["outside_share"].item() == 1


def test_counterfactual_replaces_future_prices(panel, price_forecaster):
    result = zk.scenarios.counterfactual(price_forecaster, panel, 9, {"price": 2})

    assert result["pred"].to_list() == [2] * 4


@pytest.mark.parametrize(
    "scenarios, models, error",
    [
        pytest.param({"bad": {"y": 2}}, None, "known", id="edit-target"),
        pytest.param({}, None, "named scenario", id="empty"),
        pytest.param({"base": {}}, ["unknown"], "fitted models", id="unknown-model"),
    ],
)
def test_invalid_scenarios(price_fit, scenarios, models, error):
    with pytest.raises(ValueError, match=error):
        zk.scenarios.predict(price_fit, scenarios, models=models)


def test_scenario_support_for_nested_ensembles(panel):
    panel = panel.replace(
        frame=panel.frame.with_columns(promo=pl.lit("sale")), known=["price", "promo"]
    )
    fc = zk.Forecaster(
        {
            "combined": zk.models.Ensemble("blend", "last"),
            "blend": zk.models.Ensemble("last", "price"),
            "price": zk.models.Direct(Price()),
            "last": zk.models.Naive(),
        }
    )
    fitted = fc.fit(panel.as_of(9), 2)
    edits = {"base": {}, "update": {"price": pl.col("price") - 1, "promo": "special"}}

    checks = zk.scenarios.check(fitted, edits, models=["combined"])

    assert checks.rows() == [("update", "price", 0.5), ("update", "promo", 1.0)]


def test_routing_uses_each_series_zero_share(panel, naive_forecaster):
    zero = zk.Forecaster({"zero": zk.models.Constant(0)})
    routed = zk.Routed((pl.col("zero_share") > 0.5, zero), default=naive_forecaster)

    result = zk.backtest(routed, panel, zk.splits.holdout(1))

    assert result.select("model", "pred").rows() == [("zero", 0), ("last", 10)]


def test_routes_keep_first_match_and_pass_nulls_to_the_next_rule(panel):
    first = zk.Forecaster({"first": zk.models.Constant(1)})
    second = zk.Forecaster({"second": zk.models.Constant(2)})
    default = zk.Forecaster({"default": zk.models.Constant(3)})
    routed = zk.Routed(
        (pl.when(pl.col("id") == "a").then(True), first),
        (pl.lit(True), second),
        default=default,
    )
    assert routed.forecast(panel.as_of(9), 1)["model"].to_list() == ["first", "second"]


def test_tuned_refits_the_winner_on_all_history(panel, naive_forecaster):
    pytest.importorskip("optuna")
    tuned = zk.Tuned(lambda _: naive_forecaster, 1, zk.metrics.mae(), 1)

    forecast = tuned.fit(panel.as_of(9), 2).predict()

    assert forecast["pred"].to_list() == [0, 0, 9, 9]


def test_objective_requires_a_metric(panel, naive_forecaster):
    with pytest.raises(TypeError, match="Metric"):
        zk.objective(lambda _: naive_forecaster, panel, 1, [])


@pytest.mark.parametrize(
    "feature, expectation",
    [
        pytest.param(zk.lag("y", 1), does_not_raise(), id="past-target"),
        pytest.param(
            zk.lag("y", 1).shift(-1).alias("leak"),
            pytest.raises(AssertionError, match="leakage"),
            id="future-target",
        ),
    ],
)
def test_leakage_check_detects_future_targets(panel, feature, expectation):
    # A model with no features must not short-circuit the check for the next model.
    fc = zk.Forecaster(
        {"last": zk.models.Naive(), "price": zk.models.Direct(Price(), features=[feature])}
    )

    with expectation:
        zk.testing.check_leakage(fc, panel, h=2)


def test_scenario_paths_use_the_same_residual_draws(price_fit):
    scenarios = {"base": {}, "double": {"price": 2 * pl.col("price")}}

    paths = zk.scenarios.sample(price_fit, scenarios, 8, seed=10)
    changes = zk.scenarios.compare(paths).filter(scenario="double")

    assert changes.filter(t=10)["delta"].to_list() == [11] * 16
    assert changes.filter(t=11)["delta"].to_list() == [12] * 16
