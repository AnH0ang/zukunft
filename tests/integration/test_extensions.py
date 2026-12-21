"""Model extensions at the boundaries between fitting, prediction and calibration."""

import numpy as np
import polars as pl
import pytest
from attrs import define
from polars.testing import assert_frame_equal

import zukunft as zk


def panel():
    return zk.Panel(
        pl.DataFrame(
            {
                "id": [1] * 16 + [2] * 16,
                "t": list(range(16)) * 2,
                "y": [float(i % 5) for i in range(32)],
                "price": [float(i) for i in range(16)] * 2,
            }
        ),
        keys="id",
        time="t",
        target="y",
        freq="1i",
        known="price",
    ).as_of(13)


class Average:
    def fit(self, X, y, **kwargs):
        self.mean = float(np.average(y, weights=kwargs.get("sample_weight")))

    def predict(self, X):
        return np.full(len(X), self.mean)


def test_lagged_and_future_covariate_failures():
    p = panel()
    fc = zk.Forecaster({"a": zk.models.Direct(Average())})
    with pytest.raises(ValueError, match="native"):
        fc.fit(p, 2, [0.2, 0.8])
    with pytest.raises(ValueError, match="panel.known"):
        zk.Forecaster({"x": zk.models.ARIMA(known=["absent"])}).fit(p, 2)
    with pytest.raises(ValueError, match="same hierarchy"):
        zk.explain(
            fc.replace(adjustments=[zk.adjustments.reconcile(zk.Hierarchy([], ["id"]))]), p, 2
        )
    with pytest.raises(ValueError, match="by="):
        zk.explain(
            fc.replace(models={**fc.models, "c": zk.models.Ensemble("a", by="unknown")}), p, 2
        )
    assert zk.explain(fc.replace(adjustments=[zk.adjustments.multiplier(cv=3)]), p, 2).height == 4
    f = fc.fit(p, 2)
    assert f.missing().is_empty()
    f.predict()
    assert f.report()["unseen"].sum() == 0
    other = p.replace(known=())
    with pytest.raises(ValueError, match="roles"):
        f.predict(data=other)
    with pytest.raises(ValueError, match="roles"):
        f.sample(2, data=other)


def test_quantile_requests_must_be_trained():
    package = pytest.importorskip("sklearn.ensemble")
    model = zk.models.Direct(package.GradientBoostingRegressor(n_estimators=2))
    fc = zk.Forecaster({"direct": model}, uncertainty=zk.uncertainty.quantile_regression())
    with pytest.raises(ValueError, match="quantiles="):
        fc.fit(panel(), 2)
    f = fc.fit(panel(), 2, [0.5])
    with pytest.raises(ValueError, match="fit the requested"):
        f.predict(quantiles=[0.2, 0.8])


def test_scenario_checks_dependencies_of_ensembles():
    fc = zk.Forecaster(
        {
            "trained": zk.models.Direct(Average()),
            "other": zk.models.Naive(),
            "blend": zk.models.Ensemble("other", "trained"),
        }
    )
    f = fc.fit(panel(), 2)
    edit = {"cheaper": {"price": 1.0}}
    assert zk.scenarios.predict(f, edit, models=["blend"]).height == 4
    with pytest.raises(ValueError, match="other.*price"):
        zk.scenarios.predict(f, edit)


def test_bad_local_states_predictions_and_levels():
    @define
    class Model:
        capabilities = zk.Capabilities(local=True, quantiles=True)
        invalid: str

        def fit(self, y, X, **kwargs):
            return {"id": 5} if self.invalid == "fit" else {"level": 5}

        def predict(self, state, X, **kwargs):
            return pl.DataFrame({"pred": [5.0] * (1 if self.invalid == "shape" else kwargs["h"])})

    for invalid, message in (("fit", "dictionary"), ("shape", "h rows"), ("level", "q0.1")):
        fc = zk.Forecaster({"extension": Model(invalid)})
        with pytest.raises(ValueError, match=message):
            fc.forecast(panel(), 2, [0.1])
    with pytest.raises(ValueError, match="conformal"):
        zk.Forecaster({"extension": Model("level")}).fit(panel(), 2).sample(3)


def test_smearing_and_zero_variance():
    p = panel()
    m = zk.models.Naive(transforms=[zk.transforms.log1p(bias="smearing")])
    f = zk.Forecaster({"naive": m}).fit(p, 2)
    assert f.insample()["actual"].null_count() == 0
    factor = f.state["naive.log1p"]["smearing"].item()
    assert factor > 1
    assert f.predict()["pred"][0] == pytest.approx(4 * factor - 1)
    p = p.replace(frame=p.frame.with_columns(y=pl.lit(2.0)))
    scaled = m.replace(transforms=[zk.transforms.scale()])
    f = zk.Forecaster({"level": scaled}).fit(p, 2)
    assert f.report()["reason"].str.contains("zero variance").all()
    assert f.predict()["pred"].to_list() == [2.0] * 4


def test_bag_seed_contract():
    for model, seeds, reason in (
        (zk.models.Naive(), 0, "one seed"),
        (zk.models.Naive(), 1, "seed"),
        (zk.models.Direct(Average()), 1, "random_state"),
    ):
        with pytest.raises(ValueError, match=reason):
            zk.Forecaster({"bag": zk.models.Bag(model, seeds=seeds)}).fit(panel(), 2)


def test_neural_draws_and_bag(tmp_path):
    pytest.importorskip("flax")
    pytest.importorskip("optax")
    model = zk.models.MLP(
        context=5, max_updates=1, device="cpu", loss="normal", hidden_size=8, batch_size=4
    )
    f = zk.Forecaster({"model": model}).fit(panel(), 2)
    draw = f.sample(2, seed=5)
    assert_frame_equal(draw, f.sample(2, seed=5))
    assert draw["pred"].n_unique() > 1
    bag = zk.Forecaster({"bag": zk.models.Bag(model, seeds=(12, 13))}).fit(panel(), 2)
    assert bag.predict().height == 4
    bag.save(tmp_path)
    assert len(list((tmp_path / "models").rglob("*.msgpack"))) == 2
    assert_frame_equal(bag.predict(), zk.load(tmp_path).predict())


def test_hurdle_probability_and_positive_weights():
    sklearn = pytest.importorskip("sklearn.linear_model")
    p = panel()
    p = p.replace(frame=p.frame.with_columns(w=pl.lit(1.0)), weight="w")
    model = zk.models.Hurdle(
        sklearn.LogisticRegression(), sklearn.Ridge(), features=[zk.lag("y", 1)]
    )
    fc = zk.Forecaster({"hurdle": model})
    assert fc.forecast(p, 2)["pred"].is_finite().all()
    zeros = p.replace(frame=p.frame.with_columns(y=pl.lit(0.0)))
    assert fc.forecast(zeros, 2)["pred"].sum() == 0


def test_recursive_paths_feed_back_errors():
    p = panel()
    model = zk.models.Recursive(Average(), features=[zk.lag("y", 1)])
    f = zk.Forecaster({"recursive": model}, uncertainty=zk.uncertainty.bootstrap(n=5)).fit(p, 2)
    assert f.insample().height == 26
    paths = f.sample(5)
    assert paths.height == 20
    assert paths["pred"].n_unique() > 1
    assert f.predict(quantiles=[0.1, 0.9])["q0.1"].is_finite().all()
    new = p.replace(frame=p.frame.with_columns(id=pl.col("id") + 10))
    with pytest.raises(ValueError, match="no residuals"):
        f.sample(2, data=new)


def test_routes_on_new_data():
    p = panel()
    default = zk.Forecaster({"last": zk.models.Naive()})
    other = zk.Forecaster({"mean": zk.models.HistoricAverage()})
    routed = zk.Routed((pl.col("id") == 1, other), default=other).replace(default=default)
    assert zk.explain(routed, p, h=2).height == 2
    f = routed.fit(p, 2)
    assert f.report()["model"].to_list() == ["mean", "last"]
    assert_frame_equal(f.predict(data=p), f.predict())
    assert f.sample(2).height == 8
    assert f.insample().height == 28


def test_pareto_callback_and_pruning():
    optuna = pytest.importorskip("optuna")

    def build(t):
        return zk.Forecaster({"a": zk.models.WindowAverage(t.suggest_int("w", 1, 3))})

    log = []
    cv = zk.splits.holdout(2)
    result = zk.tune(
        build,
        panel(),
        cv,
        [zk.metrics.mae(), zk.metrics.mse()],
        2,
        log=lambda study, t: log.append(t.number),
    )
    assert log == [0, 1] and result.pareto
    result = zk.tune(
        build, panel(), cv, zk.metrics.mae(), 1, pruner=optuna.pruners.ThresholdPruner(upper=-1)
    )
    assert result.trials["state"].item() == "PRUNED"


def test_unavailable_paths_and_stale_state(tmp_path):
    p = panel()
    naive = zk.Forecaster({"a": zk.models.Naive()})
    empty = naive.replace(min_history=100).fit(p, 2)
    assert empty.sample(3).is_empty()
    cuts = pl.DataFrame(schema={"fold": pl.UInt32, "cutoff": pl.Int64})
    with pytest.raises(ValueError, match="one fold"):
        zk.backtest(naive, p, cuts, h=2, sink=tmp_path)
    assert not list(tmp_path.iterdir())

    short = p.replace(frame=p.frame.filter((pl.col("id") == 1) | (pl.col("t") >= 10)))
    skipped = naive.replace(min_history=6).fit(short, 2)
    assert skipped.predict(where=pl.col("id") == 2).is_empty()
    # Restricting to a single key should skip the other fitted leaf.
    fallback = naive.replace(min_history=6, fallback=zk.models.Constant(1)).fit(short, 2)
    assert (
        fallback.sample(2, data=short.replace(frame=short.frame.filter(pl.col("id") == 1))).height
        == 4
    )

    f = naive.fit(p, 2)
    f.save(tmp_path)
    spec = tmp_path / "spec.bin"
    spec.write_bytes(spec.read_bytes().replace(b"\x8c\x07parquet", b"\x8c\x07unknown", 1))
    with pytest.raises(ValueError, match="Unknown saved model format"):
        zk.load(tmp_path)


def test_sampling_requires_shared_dates():
    p = panel().replace(known=())
    apart = p.replace(
        frame=p.frame.with_columns(t=pl.col("t") + 100 * pl.col("id")), cutoff="series"
    )
    f = zk.Forecaster({"a": zk.models.Naive()}).fit(apart, 2)
    with pytest.raises(ValueError, match="common residual dates"):
        f.sample(3)
    assert f.sample(3, dependence="independent").height == 12
    fixed = p.replace(frame=p.frame.with_columns(y=pl.lit(7.0)))
    f = zk.Forecaster({"a": zk.models.Naive()}).fit(fixed, 2)
    assert f.sample(2, errors="t")["pred"].to_list() == [7.0] * 8


def test_transfer_and_partial_calibration_errors():
    p = panel()
    direct = zk.models.Direct(Average())
    fc = zk.Forecaster({"direct": direct})
    new = p.replace(frame=p.frame.with_columns(id=pl.col("id") + 10))
    with pytest.raises(ValueError, match="complete backtest"):
        fc.fit(p, 2).sample(3, data=new)
    with pytest.raises(ValueError, match="enough history"):
        fc.fit(p.as_of(2), 2).sample(3)
    fit = fc.replace(uncertainty=zk.uncertainty.conformal(cv=4)).fit(p, 2)
    with pytest.raises(ValueError, match="lacks conformal"):
        fit.sample(3, data=new)
    # Every step has observations, but each validation fold is missing one step.
    holes = p.replace(
        frame=p.frame.with_columns(y=pl.when(~pl.col("t").is_in([6, 9, 10, 13])).then(pl.col("y")))
    )
    with pytest.raises(ValueError, match="complete residual paths"):
        fc.fit(holes, 2).sample(3, dependence="independent")
    with pytest.raises(ValueError, match="one complete error path"):
        fc.replace(uncertainty=zk.uncertainty.conformal(cv=4)).fit(holes, 2).sample(3)
