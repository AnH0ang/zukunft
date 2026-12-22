import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
def panel():
    frame = pl.DataFrame({"id": range(4)}).join(pl.DataFrame({"t": range(28)}), how="cross")
    values = (pl.col("t") + 1) * (pl.col("id") + 1)
    return zk.Panel(frame.with_columns(y=values), keys="id", time="t", target="y", freq="1i")


@pytest.fixture
def regional_panel(panel):
    frame = panel.frame.with_columns(region=pl.col("id") % 2)
    return panel.replace(frame=frame, static="region")


def test_ensemble_forecast(panel):
    fc = zk.Forecaster(
        {
            "last": zk.models.Naive(),
            "seasonal": zk.models.SeasonalNaive(season=4),
            "mean": zk.models.Ensemble("last", "seasonal"),
        }
    )

    pred = fc.forecast(panel, 3, zk.interval(0.8), where=pl.col("id") == 0)

    assert pred.filter(model="last")["pred"].to_list() == [28, 28, 28]
    assert pred.filter(model="seasonal")["pred"].to_list() == [25, 26, 27]
    assert pred.filter(model="mean")["pred"].to_list() == [26.5, 27, 27.5]


def test_sliding_backtest_skips_the_gap(panel, naive_forecaster):
    cv = zk.splits.sliding(h=2, folds=2, history=10)

    result = zk.backtest(naive_forecaster, panel, cv, gap=2, refit=False, where=pl.col("id") == 0)

    assert result.select("step", "pred", "actual").rows() == [
        (3, 22, 25),
        (4, 22, 26),
        (3, 24, 27),
        (4, 24, 28),
    ]


def test_conformal_interval_uses_the_one_step_error(panel):
    fc = zk.Forecaster({"last": zk.models.Naive()}, uncertainty=zk.uncertainty.conformal(cv=3))

    pred = fc.forecast(panel, 2, zk.interval(0.8))

    assert pred.select("q0.1", "pred", "q0.9").row(0) == pytest.approx((27, 28, 29))


def test_nested_ensemble_plan_excludes_unrelated_models(panel):
    fc = zk.Forecaster(
        {
            "best": zk.models.Ensemble("blend", "last", method="best", cv=2),
            "unrelated": zk.models.Constant(0),
            "blend": zk.models.Ensemble("last", "mean"),
            "last": zk.models.Naive(),
            "mean": zk.models.HistoricAverage(),
        },
        uncertainty=zk.uncertainty.conformal(cv=2),
    )

    plan = zk.explain(fc, panel, cv=zk.splits.holdout(2))

    inner = plan.filter(pl.col("stage") == "conformal[0].best")
    assert inner["model"].to_list() == ["last", "mean", "blend"] * 2


def test_no_missing_inputs_without_known_columns(panel, naive_forecaster):
    fit = naive_forecaster.fit(panel, 2)

    missing = fit.missing()

    assert missing.is_empty()
    assert missing.columns == ["id", "t", "column"]


@pytest.fixture
def with_fallback(panel):
    short = panel.replace(frame=panel.frame.filter((pl.col("id") != 1) | (pl.col("t") >= 15)))
    fc = zk.Forecaster({"last": zk.models.Naive()}, min_history=20, fallback=zk.models.Constant(0))

    return fc.fit(short, h=1)


def test_short_series_uses_fallback(with_fallback):
    pred = with_fallback.predict()

    assert pred["pred"].to_list() == [28, 0, 84, 112]


def test_sampling_a_subset_skips_unused_fallback(panel, with_fallback):
    original = panel.replace(frame=panel.frame.filter(pl.col("id") == 0))

    samples = with_fallback.sample(2, data=original)

    assert samples["id"].to_list() == [0, 0]


def test_best_ensemble_uses_the_winning_model_in_each_region(regional_panel):
    fc = zk.Forecaster(
        {
            "last": zk.models.Naive(),
            "seasonal": zk.models.SeasonalNaive(season=4),
            "best": zk.models.Ensemble("last", "seasonal", method="best", by="region"),
        },
        adjustments=[zk.adjustments.multiplier(by="region", cv=2)],
    )

    pred = fc.forecast(regional_panel, 2)

    assert "region" not in pred
    assert_frame_equal(
        pred.filter(model="best").drop("model"), pred.filter(model="last").drop("model")
    )


def test_scoring_by_static_column(regional_panel, naive_forecaster):
    bt = zk.backtest(naive_forecaster, regional_panel, zk.splits.holdout(1))

    scores = zk.evaluate(bt.lazy(), zk.metrics.mae(), by="region", panel=regional_panel).collect()

    assert scores.sort("region").rows() == [(0, 2.0), (1, 3.0)]


@pytest.mark.parametrize(
    "stage, error",
    [
        pytest.param(zk.transforms.scale(by="absent"), "by=", id="unknown-group"),
        pytest.param(zk.transforms.scale(on="t"), "keys or time", id="time-column"),
    ],
)
def test_explain_rejects_bad_transform_columns(panel, stage, error):
    fc = zk.Forecaster({"last": zk.models.Naive(transforms=[stage])})

    with pytest.raises(ValueError, match=error):
        zk.explain(fc, panel, 2)


def test_explain_rejects_unknown_calibration_group(panel):
    fc = zk.Forecaster({"last": zk.models.Naive()}, uncertainty=zk.uncertainty.conformal(by="oops"))

    with pytest.raises(ValueError, match="conformal"):
        zk.explain(fc, panel, 2)


def test_quantile_loss_requires_quantiles(panel):
    fc = zk.Forecaster({"mlp": zk.models.MLP(loss="quantile", max_updates=1)})

    with pytest.raises(ValueError, match="quantiles"):
        fc.fit(panel, 2)


def test_required_fit_horizon_enforced_for_extensions(panel):
    class Local:
        capabilities = zk.Capabilities(local=True, requires_h=True)

        def fit(self, y, X, **kwargs):
            return {"mean": y.mean()}

        def predict(self, state, X, **kwargs):
            return pl.DataFrame({"pred": [state["mean"]] * kwargs["h"]})

    f = zk.Forecaster({"custom": Local()}).fit(panel, 2)
    with pytest.raises(ValueError, match="custom"):
        f.predict(h=3)


def test_explain_tuned_does_not_fit(panel):
    pytest.importorskip("optuna")

    class NeverTrain:
        capabilities = zk.Capabilities(local=True)

        def fit(self, y, X, **kwargs):
            raise AssertionError("explain must not train")

    tuned = zk.Tuned(
        lambda trial: zk.Forecaster({"a": NeverTrain()}), cv=2, metric=zk.metrics.mae()
    )

    plan = zk.explain(tuned.replace(n_trials=4), panel, h=2)

    assert plan.height == 4 * 2 + 1
    assert set(plan["model"]) == {"a"}


def test_missing_checks_only_requested_forecast_times(naive_forecaster):
    panel = zk.Panel(
        pl.DataFrame(
            {
                "id": [1] * 6,
                "time": [0, 2, 4, 6, 7, 10],
                "y": [2, 1, 3, None, None, None],
                "event": [1, 1, 1, 1, None, None],
            }
        ),
        keys="id",
        time="time",
        target="y",
        known=["event"],
        freq="2i",
    )
    fit = naive_forecaster.fit(panel.as_of(4), h=2)

    assert fit.missing().rows() == [(1, 8, "event")]
    assert fit.missing(1).is_empty()
    assert fit.predict(1)["time"].to_list() == [6]
    with pytest.raises(ValueError, match="known"):
        fit.predict()
