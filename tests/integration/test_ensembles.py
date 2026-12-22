"""Combining named models and seeded replicas."""

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def test_ensemble_averages_each_forecast_step(trend_panel):
    models = {
        "last": zk.models.Naive(),
        "seasonal": zk.models.SeasonalNaive(season=4),
        "mean": zk.models.Ensemble("last", "seasonal"),
    }

    result = zk.Forecaster(models).forecast(
        trend_panel, 3, zk.interval(0.8), where=pl.col("id") == 0
    )

    assert result.filter(model="last")["pred"].to_list() == [28, 28, 28]
    assert result.filter(model="seasonal")["pred"].to_list() == [25, 26, 27]
    assert result.filter(model="mean")["pred"].to_list() == [26.5, 27, 27.5]


@pytest.mark.parametrize("method", ["median", "trimmed"])
def test_robust_ensemble_excludes_extremes(trend_panel, method):
    models = {
        "low": zk.models.Constant(-2),
        "middle": zk.models.Constant(5),
        "high": zk.models.Constant(20000),
        "blend": zk.models.Ensemble("low", "middle", "high", method=method, trim=0.4),
    }

    result = zk.Forecaster(models).forecast(trend_panel, 1)

    assert result.filter(model="blend")["pred"].to_list() == [5] * 4


def test_nested_plan_only_calibrates_dependencies(trend_panel):
    models = {
        "best": zk.models.Ensemble("blend", "last", method="best", cv=2),
        "unrelated": zk.models.Constant(0),
        "blend": zk.models.Ensemble("last", "mean"),
        "last": zk.models.Naive(),
        "mean": zk.models.HistoricAverage(),
    }
    forecaster = zk.Forecaster(models, uncertainty=zk.uncertainty.conformal(cv=2))

    plan = zk.explain(forecaster, trend_panel, cv=zk.splits.holdout(2))

    inner = plan.filter(stage="conformal[0].best")
    assert inner["model"].to_list() == ["last", "mean", "blend"] * 2


def test_best_model_is_selected_within_each_region(trend_panel):
    # A trend favors the last observation. A four-step cycle favors the seasonal model.
    region = pl.col("id") % 2
    values = pl.when(region == 0).then("y").otherwise(pl.col("t") % 4 + 1)
    panel = trend_panel.replace(
        frame=trend_panel.frame.with_columns(region=region, y=values), static="region"
    )
    models = {
        "last": zk.models.Naive(),
        "seasonal": zk.models.SeasonalNaive(season=4),
        "best": zk.models.Ensemble("last", "seasonal", method="best", by="region"),
    }
    forecaster = zk.Forecaster(models, adjustments=[zk.adjustments.multiplier(by="region", cv=2)])

    result = forecaster.forecast(panel, 2)

    assert "region" not in result
    for group, winner in [(0, "last"), (1, "seasonal")]:
        forecasts = result.filter(region == group)
        expected = forecasts.filter(model=winner).drop("model")
        assert_frame_equal(forecasts.filter(model="best").drop("model"), expected)


def test_ensemble_has_no_training_frame(trend_panel):
    forecaster = zk.Forecaster({"last": zk.models.Naive(), "blend": zk.models.Ensemble("last")})

    with pytest.raises(ValueError, match="no training frame"):
        forecaster.training_frame(trend_panel, "blend")


def test_bag_reuses_its_seeds(synthetic):
    forest = pytest.importorskip("sklearn.ensemble")
    model = zk.models.Direct(
        forest.RandomForestRegressor(n_estimators=2), features=[zk.lag("y", 1)]
    )
    forecaster = zk.Forecaster({"bag": zk.models.Bag(model, seeds=2)})

    first = forecaster.forecast(synthetic.train, 2)
    second = forecaster.forecast(synthetic.train, 2)

    assert_frame_equal(first, second)


@pytest.mark.parametrize(
    "seeds, reason", [(0, "one seed"), (1, "seed")], ids=["no-replicas", "no-seed-option"]
)
def test_bag_requires_seedable_replicas(price_panel, seeds, reason):
    bag = zk.models.Bag(zk.models.Naive()).replace(seeds=seeds)

    with pytest.raises(ValueError, match=reason):
        zk.Forecaster({"bag": bag}).fit(price_panel, 2)


def test_bag_requires_estimator_random_state(price_panel, mean_regressor):
    bag = zk.models.Bag(zk.models.Direct(mean_regressor)).replace(seeds=1)

    with pytest.raises(ValueError, match="random_state"):
        zk.Forecaster({"bag": bag}).fit(price_panel, 2)


def test_bag_neural_replicas(price_panel):
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    model = zk.models.MLP(
        context=5, max_updates=1, device="cpu", loss="normal", hidden_size=8, batch_size=4
    )
    forecaster = zk.Forecaster({"bag": zk.models.Bag(model, seeds=(12, 13))})

    result = forecaster.fit(price_panel, 2).predict()

    assert result.select("id", "step").rows() == [(1, 1), (1, 2), (2, 1), (2, 2)]
    assert result["pred"].is_finite().all()
