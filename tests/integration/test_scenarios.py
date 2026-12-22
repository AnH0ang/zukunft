"""An estimator that simply returns price makes scenario effects exact."""

import polars as pl
import pytest

import zukunft as zk


class Price:
    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[:, 0]


@pytest.fixture
def forecaster():
    return zk.Forecaster({"price": zk.models.Direct(Price())})


@pytest.fixture
def fitted(forecaster, demand):
    return forecaster.fit(demand.as_of(9), h=2)


@pytest.fixture
def prices():
    return {"base": {}, **zk.scenarios.sweep("price", [2])}


def test_doubling_price_doubles_the_forecast(fitted, prices):
    forecasts = zk.scenarios.predict(fitted, prices)

    comparison = zk.scenarios.compare(forecasts.lazy()).collect()

    doubled = comparison.filter(scenario="price_x2")
    assert doubled["pred"].to_list() == [22, 24] * 2
    assert doubled["ratio"].to_list() == [2] * 4


def test_doubled_prices_exceed_the_training_range(fitted, prices):
    result = zk.scenarios.check(fitted, prices)

    assert result.rows() == [("price_x2", "price", 1.0)]


def test_counterfactual_replaces_future_prices(forecaster, demand):
    result = zk.scenarios.counterfactual(forecaster, demand, 9, {"price": 2})

    assert result["pred"].to_list() == [2] * 4
    assert result["actual"].to_list() == [1, 0, 10, 11]


def test_scenarios_share_residual_draws(fitted):
    edits = {"base": {}, "double": {"price": 2 * pl.col("price")}}

    paths = zk.scenarios.sample(fitted, edits, 8, seed=10)

    changes = zk.scenarios.compare(paths).filter(scenario="double")
    assert changes.sort("t")["delta"].to_list() == [11] * 16 + [12] * 16


@pytest.mark.parametrize(
    "scenarios, models, error",
    [
        ({"bad": {"y": 2}}, None, "known"),
        ({}, None, "named scenario"),
        ({"base": {}}, ["unknown"], "fitted models"),
    ],
    ids=["target-edit", "empty", "unknown-model"],
)
def test_invalid_scenario_requests(fitted, scenarios, models, error):
    with pytest.raises(ValueError, match=error):
        zk.scenarios.predict(fitted, scenarios, models=models)


def test_nested_ensemble_checks_support_of_its_inputs(demand):
    panel = demand.replace(
        frame=demand.frame.with_columns(promo=pl.lit("sale")), known=["price", "promo"]
    )
    models = {
        "combined": zk.models.Ensemble("blend", "last"),
        "blend": zk.models.Ensemble("last", "price"),
        "price": zk.models.Direct(Price()),
        "last": zk.models.Naive(),
    }
    fit = zk.Forecaster(models).fit(panel.as_of(9), 2)
    edits = {"base": {}, "update": {"price": pl.col("price") - 1, "promo": "special"}}

    checks = zk.scenarios.check(fit, edits, models=["combined"])

    assert checks.rows() == [("update", "price", 0.5), ("update", "promo", 1.0)]


@pytest.fixture
def blend(price_panel, mean_regressor):
    models = {
        "trained": zk.models.Direct(mean_regressor),
        "other": zk.models.Naive(),
        "blend": zk.models.Ensemble("other", "trained"),
    }
    return zk.Forecaster(models).fit(price_panel, 2)


def test_ensemble_inherits_member_inputs(blend):
    result = zk.scenarios.predict(blend, {"cheaper": {"price": 1.0}}, models=["blend"])

    assert result["model"].to_list() == ["blend"] * 4


def test_edit_must_reach_every_requested_model(blend):
    with pytest.raises(ValueError, match=r"other.*price"):
        zk.scenarios.predict(blend, {"cheaper": {"price": 1.0}})
