"""Routing by series and tuning over validation folds."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def test_route_intermittent_demand_to_zero(naive, demand):
    zero = zk.Forecaster({"zero": zk.models.Constant(0)})
    routed = zk.Routed((pl.col("zero_share") > 0.5, zero), default=naive)

    result = zk.backtest(routed, demand, zk.splits.holdout(1))

    assert result.select("id", "model", "pred").rows() == [("a", "zero", 0), ("b", "last", 10)]


def test_first_match_wins_and_null_falls_through(demand):
    first = zk.Forecaster({"first": zk.models.Constant(1)})
    second = zk.Forecaster({"second": zk.models.Constant(2)})
    default = zk.Forecaster({"default": zk.models.Constant(3)})
    routed = zk.Routed(
        (pl.when(pl.col("id") == "a").then(True), first),
        (pl.lit(True), second),
        default=default,
    )

    result = routed.forecast(demand.as_of(9), 1)

    assert result.select("model", "pred").rows() == [("first", 1), ("second", 2)]


@pytest.fixture
def routed(naive):
    mean = zk.Forecaster({"mean": zk.models.HistoricAverage()})
    return zk.Routed((pl.col("id") == 1, mean), default=mean).replace(default=naive)


def test_route_plan_matches_fitted_models(routed, price_panel):
    plan = zk.explain(routed, price_panel, h=2)
    fitted = routed.fit(price_panel, 2)

    assert plan.height == 2
    assert fitted.report()["model"].to_list() == ["mean", "last"]


def test_routed_predictions_accept_new_data(routed, price_panel):
    fitted = routed.fit(price_panel, 2)

    assert_frame_equal(fitted.predict(data=price_panel), fitted.predict())
    assert fitted.sample(2).height == 8
    assert fitted.insample().height == 28


def build_average(trial):
    window = trial.suggest_int("w", 1, 3)
    return zk.Forecaster({"avg": zk.models.WindowAverage(window)})


def test_objective_requires_a_metric(demand):
    with pytest.raises(TypeError, match="Metric"):
        zk.objective(build_average, demand, 1, [])


def test_objective_inherits_metric_direction(demand):
    metric = zk.metrics.mae()

    objective = zk.objective(build_average, demand, zk.splits.holdout(2), metric)

    assert objective.direction == metric.direction == "minimize"


@pytest.fixture
def optuna():
    return pytest.importorskip("optuna")


def test_tuning_logs_every_trial(optuna, price_panel):
    log = []
    metrics = [zk.metrics.mae(), zk.metrics.mse()]

    result = zk.tune(
        build_average,
        price_panel,
        zk.splits.holdout(2),
        metrics,
        2,
        log=lambda study, trial: log.append(trial.number),
    )

    assert log == [0, 1]
    assert result.pareto


def test_pruned_trial_is_reported(optuna, price_panel):
    pruner = optuna.pruners.ThresholdPruner(upper=-1)

    result = zk.tune(
        build_average, price_panel, zk.splits.holdout(2), zk.metrics.mae(), 1, pruner=pruner
    )

    assert result.trials["state"].item() == "PRUNED"


def test_tuned_refits_winner_on_full_history(optuna, naive, demand):
    tuned = zk.Tuned(lambda _: naive, cv=1, metric=zk.metrics.mae(), n_trials=1)

    result = tuned.fit(demand.as_of(9), 2).predict()

    assert result["pred"].to_list() == [0, 0, 9, 9]


def test_explain_counts_trials_and_refit_without_training(optuna, trend_panel):
    class NeverTrain:
        capabilities = zk.Capabilities(local=True)

        def fit(self, y, X, **kwargs):
            pytest.fail("explain trained a model")

    tuned = zk.Tuned(
        lambda _: zk.Forecaster({"model": NeverTrain()}), cv=2, metric=zk.metrics.mae()
    )

    plan = zk.explain(tuned.replace(n_trials=4), trend_panel, h=2)

    assert plan["model"].to_list() == ["model"] * (4 * 2 + 1)
