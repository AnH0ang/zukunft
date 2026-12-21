import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def panel():
    df = pl.DataFrame(
        {
            "id": [i for i in range(4) for _ in range(28)],
            "t": list(range(28)) * 4,
            "y": [float((t + 1) * (i + 1)) for i in range(4) for t in range(28)],
        }
    )
    return zk.Panel(
        df.sample(fraction=1, shuffle=True, seed=1), keys="id", time="t", target="y", freq="1i"
    )


def test_full_path(tmp_path):
    p = panel()
    fc = zk.Forecaster(
        {
            "a": zk.models.Naive(),
            "b": zk.models.SeasonalNaive(season=4),
            "c": zk.models.Ensemble("a", "b"),
        }
    )
    q = zk.interval(0.8)
    f = fc.fit(p, 3, q)
    pred = f.predict()
    assert pred.columns == ["id", "t", "model", "cutoff", "step", "pred", "q0.1", "q0.9"]
    assert pred.schema["step"] == pl.UInt32
    assert pred.schema["model"] == pl.Categorical
    assert pred["pred"].head(9).to_list() == [28, 28, 28, 25, 26, 27, 26.5, 27, 27.5]
    assert len(f.report()) == 12
    assert f.missing().is_empty()
    assert f.missing().columns == ["id", "t", "column"]
    assert_frame_equal(f.predict(where=pl.col("id") == 1), pred.filter(pl.col("id") == 1))
    assert_frame_equal(f.predict(sink=tmp_path / "pred").collect(), pred)
    f.save(tmp_path / "fitted")
    assert_frame_equal(zk.load(tmp_path / "fitted").predict(), pred)
    assert_frame_equal(f.sample(3), f.sample(3))
    assert f.sample(3).height == 3 * pred.height
    cv = zk.splits.sliding(h=2, folds=2, history=10, gap=2)
    bt = zk.backtest(fc, p, cv, refit=False)
    assert bt["step"].unique().sort().to_list() == [3, 4]
    assert bt["actual"].null_count() == 0
    assert_frame_equal(bt, zk.backtest(fc, p, cv))


def test_conformal():
    p = panel()
    fc = zk.Forecaster({"a": zk.models.Naive()}, uncertainty=zk.uncertainty.conformal(cv=3))
    f = fc.fit(p, 2, zk.interval(0.8))
    assert len(f.state["conformal"]) == 24
    pred = f.predict()
    assert pred["q0.1"][0] == pytest.approx(27)
    assert pred["q0.9"][0] == pytest.approx(29)
    assert f.sample(4).height == 32
    with pytest.raises(ValueError, match="residuals"):
        f.predict(quantiles=[0.01])


def test_inner_ensemble():
    fc = zk.Forecaster(
        {
            "a": zk.models.Naive(),
            "b": zk.models.SeasonalNaive(season=4),
            "c": zk.models.Ensemble("a", "b", method="best", by="id"),
        }
    )
    p = panel()
    pred = fc.forecast(p, 3)
    assert pred.filter(pl.col("model") == "a")["pred"].equals(
        pred.filter(pl.col("model") == "c")["pred"]
    )
    assert zk.explain(fc, p, h=3).height >= 8


def test_nested_combination_trains_only_its_transitive_members():
    fc = zk.Forecaster(
        {
            "best": zk.models.Ensemble("blend", "last", method="best", cv=2),
            "unrelated": zk.models.Constant(0),
            "blend": zk.models.Ensemble("last", "mean"),
            "last": zk.models.Naive(),
            "mean": zk.models.HistoricAverage(),
        }
    )
    p = panel()
    plan = zk.explain(fc, p, h=2)
    inner = plan.filter(pl.col("stage") == "best")
    assert inner["model"].to_list() == ["last", "mean", "blend"] * 2
    fit = fc.fit(p, 2)
    assert set(fit.state["best"]["model"]) == {"last", "blend"}
    selected = zk.scenarios.predict(fit, {"base": {}}, models=["best"])
    assert_frame_equal(selected.drop("scenario"), fit.predict().filter(pl.col("model") == "best"))


def test_local_and_fallback():
    class Last:
        capabilities = zk.Capabilities(local=True, requires_h=False)

        def fit(self, y, X, *, h, quantiles):
            return {"last": y[-1]}

        def predict(self, state, X, *, h, quantiles):
            return pl.DataFrame({"pred": [state["last"]] * h})

    fc = zk.Forecaster({"a": Last()}, min_history=20, fallback=zk.models.Constant(0))
    p = panel()
    p = p.replace(frame=p.frame.filter((pl.col("id") != 1) | (pl.col("t") >= 15)))
    f = fc.fit(p, h=2)
    assert f.report()["status"].to_list() == ["fitted", "fallback", "fitted", "fitted"]
    assert f.predict()["pred"].to_list() == [28, 28, 0, 0, 84, 84, 112, 112]


def test_group_by_static_across_scoring_combination_and_adjustment():
    p = panel()
    p = p.replace(frame=p.frame.with_columns(region=(pl.col("id") % 2)), static="region")
    fc = zk.Forecaster(
        {
            "a": zk.models.Naive(),
            "b": zk.models.SeasonalNaive(season=4),
            "c": zk.models.Ensemble("a", "b", method="best", by="region"),
        },
        adjustments=[zk.adjustments.multiplier(by="region", cv=2)],
    )
    f = fc.fit(p, 2)
    assert f.state["c"].sort("region", "model")["weight"].to_list() == [1.0, 0.0, 1.0, 0.0]
    assert f.state["multiplier"].height == 6
    for pred in (f.predict(), f.sample(3)):
        assert "region" not in pred
        assert pred["pred"].null_count() == 0
        assert_frame_equal(
            pred.filter(pl.col("model") == "a").drop("model"),
            pred.filter(pl.col("model") == "c").drop("model"),
        )
    bt = zk.backtest(fc, p, zk.splits.holdout(2))
    assert (
        zk.evaluate(bt.lazy(), zk.metrics.mae(), by=["region", "model"], panel=p).collect().height
        == 6
    )


def test_bind_rejects_bad_columns_before_training():
    p = panel()
    for model, error in [
        (zk.models.Naive(transforms=[zk.transforms.scale(by="absent")]), "by="),
        (zk.models.Naive(transforms=[zk.transforms.scale(on="t")]), "keys or time"),
    ]:
        with pytest.raises(ValueError, match=error):
            zk.explain(zk.Forecaster({"a": model}), p, 2)
    with pytest.raises(ValueError, match="conformal"):
        zk.explain(
            zk.Forecaster(
                {"a": zk.models.Naive()}, uncertainty=zk.uncertainty.conformal(by="oops")
            ),
            p,
            2,
        )
    with pytest.raises(ValueError, match="quantiles"):
        zk.Forecaster({"a": zk.models.MLP(loss="quantile", max_updates=1)}).fit(p, 2)


def test_required_fit_horizon_enforced_for_extensions():
    class Local:
        capabilities = zk.Capabilities(local=True, requires_h=True)

        def fit(self, y, X, **kwargs):
            return {"mean": y.mean()}

        def predict(self, state, X, **kwargs):
            return pl.DataFrame({"pred": [state["mean"]] * kwargs["h"]})

    f = zk.Forecaster({"custom": Local()}).fit(panel(), 2)
    with pytest.raises(ValueError, match="custom"):
        f.predict(h=3)


def test_explain_nested_validation_fits():
    fc = zk.Forecaster(
        {
            "a": zk.models.Naive(),
            "b": zk.models.HistoricAverage(),
            "blend": zk.models.Ensemble("a", "b", method="best", cv=2),
        },
        uncertainty=zk.uncertainty.conformal(cv=3),
    )
    plan = zk.explain(fc, panel(), cv=zk.splits.expanding(2, 2))
    # Two members, a blend, and two validation fits for each member.
    assert plan.height == 2 * (1 + 3) * (3 + 2 * 2)
    assert plan["fold"].unique().sort().to_list() == [0, 1]


def test_explain_tuned_does_not_fit():
    pytest.importorskip("optuna")

    class NeverTrain:
        capabilities = zk.Capabilities(local=True)

        def fit(self, y, X, **kwargs):
            raise AssertionError("explain must not train")

    tuned = zk.Tuned(
        lambda trial: zk.Forecaster({"a": NeverTrain()}), cv=2, metric=zk.metrics.mae(), n_trials=4
    )
    plan = zk.explain(tuned, panel(), h=2)
    assert plan.height == 4 * 2 + 1
    assert set(plan["model"]) == {"a"}


def test_missing_checks_only_requested_forecast_times():
    p = zk.Panel(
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
    fit = zk.Forecaster({"last": zk.models.Naive()}).fit(p.as_of(4), h=2)
    assert fit.missing().rows() == [(1, 8, "event")]
    assert fit.missing(1).is_empty()
    assert fit.predict(1)["time"].to_list() == [6]


def test_forecast_does_not_extend_an_already_verified_known_grid(monkeypatch):
    LinearRegression = pytest.importorskip("sklearn.linear_model").LinearRegression

    p = panel().replace(frame=panel().frame.with_columns(x=pl.col("t")), known=["x"]).as_of(24)
    fit = zk.Forecaster({"linear": zk.models.Recursive(LinearRegression())}).fit(p, h=3)

    def unexpected_grid(*args, **kwargs):
        pytest.fail("A complete future covariate already proves every forecast row is present")

    monkeypatch.setattr(zk.Panel, "extend", unexpected_grid)
    assert fit.predict().height == 12
