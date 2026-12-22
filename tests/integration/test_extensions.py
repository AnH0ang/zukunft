"""Model extensions at the boundaries between fitting, prediction and calibration."""

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.fixture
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


@pytest.fixture
def direct_forecaster():
    return zk.Forecaster({"direct": zk.models.Direct(Average())})


def test_direct_requires_a_quantile_method(panel, direct_forecaster):
    with pytest.raises(ValueError, match="native"):
        direct_forecaster.fit(panel, 2, [0.2, 0.8])


def test_regressor_must_be_declared_as_known(panel):
    fc = zk.Forecaster({"regression": zk.models.ARIMA(known=["absent"])})

    with pytest.raises(ValueError, match=r"panel\.known"):
        fc.fit(panel, 2)


def test_explain_includes_multiplier_calibration(panel, direct_forecaster):
    fc = direct_forecaster.replace(adjustments=[zk.adjustments.multiplier(cv=3)])

    plan = zk.explain(fc, panel, 2)

    assert plan.filter(stage="multiplier").height == 3


def test_explain_requires_matching_hierarchy(panel):
    stage = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]))
    fc = zk.Forecaster({"last": zk.models.Naive()}, adjustments=[stage])

    with pytest.raises(ValueError, match="same hierarchy"):
        zk.explain(fc, panel, 2)


def test_explain_rejects_unknown_ensemble_group(panel):
    fc = zk.Forecaster(
        {"last": zk.models.Naive(), "blend": zk.models.Ensemble("last", by="unknown")}
    )

    with pytest.raises(ValueError, match="by="):
        zk.explain(fc, panel, 2)


def test_prediction_requires_the_fitted_roles(panel, direct_forecaster):
    fit = direct_forecaster.fit(panel, 2)
    other = panel.replace(known=())

    with pytest.raises(ValueError, match="roles"):
        fit.predict(data=other)
    with pytest.raises(ValueError, match="roles"):
        fit.sample(2, data=other)


@pytest.fixture
def quantile_forecaster():
    package = pytest.importorskip("sklearn.ensemble")
    model = zk.models.Direct(package.GradientBoostingRegressor(n_estimators=2))
    return zk.Forecaster({"direct": model}, uncertainty=zk.uncertainty.quantile_regression())


def test_quantile_regression_requires_training_levels(panel, quantile_forecaster):
    with pytest.raises(ValueError, match="quantiles="):
        quantile_forecaster.fit(panel, 2)


def test_prediction_rejects_untrained_quantiles(panel, quantile_forecaster):
    fit = quantile_forecaster.fit(panel, 2, [0.5])

    with pytest.raises(ValueError, match="fit the requested"):
        fit.predict(quantiles=[0.2, 0.8])


def test_inputs_resolve_extension_roles_and_ensemble_members_in_training_order(panel):
    class Extension:
        capabilities = SimpleNamespace(local=True, static=False, known=True, observed=False)

    fc = zk.Forecaster(
        {
            "blend": zk.models.Ensemble("last", "custom"),
            "custom": Extension(),
            "last": zk.models.Naive(),
        }
    )
    panel = panel.replace(
        frame=panel.frame.with_columns(shop=pl.lit(1), stock=pl.col("y")),
        static="shop",
        observed="stock",
    )
    inputs = fc.inputs(panel)

    assert inputs.rows() == [
        ("last", "y", "target"),
        ("custom", "y", "target"),
        ("custom", "price", "known"),
        ("blend", "last", "model"),
        ("blend", "custom", "model"),
    ]


def test_scenario_checks_dependencies_of_ensembles(panel):
    fc = zk.Forecaster(
        {
            "trained": zk.models.Direct(Average()),
            "other": zk.models.Naive(),
            "blend": zk.models.Ensemble("other", "trained"),
        }
    )
    fit = fc.fit(panel, 2)
    edit = {"cheaper": {"price": 1.0}}

    assert zk.scenarios.predict(fit, edit, models=["blend"]).height == 4
    with pytest.raises(ValueError, match=r"other.*price"):
        zk.scenarios.predict(fit, edit)


class Last:
    capabilities = zk.Capabilities(local=True, quantiles=True)

    def fit(self, y, X, **kwargs):
        if y.min() < 0:
            raise ValueError("negative inputs")
        return {"value": y[-1]}

    def predict(self, state, X, *, h, **kwargs):
        return pl.DataFrame({"pred": [state["value"]] * h})


def test_local_extension_passes_model_checks():
    zk.testing.check_model(Last())


@pytest.mark.parametrize(
    "h, expected_history, expected_future",
    [
        (1, [[1, 2], [2, 3], [10, 20]], [[3], [4], [30]]),
        (2, [[1, 2]], [[3, 4]]),
    ],
    ids=["overlapping-windows", "skip-short-series"],
)
def test_batch_windows_stay_within_series(h, expected_history, expected_future):
    rows = pl.DataFrame(
        {"id": [1, 2, 1, 2, 1, 2, 1], "t": [1, 1, 0, 0, 3, 2, 2], "y": [2, 20, 1, 10, 4, 30, 3]}
    )
    panel = zk.Panel(rows, keys="id", time="t", target="y", freq="1i")
    batch = zk.Batch(rows, panel.roles)

    history, future = batch.windows(context=2, h=h)

    np.testing.assert_array_equal(history, expected_history)
    np.testing.assert_array_equal(future, expected_future)


def test_per_series_failure_is_isolated(panel):
    y = pl.when(pl.col("id") == 2).then(-1).otherwise("y")
    fc = zk.Forecaster({"last": Last()}, fallback=zk.models.Constant(5))

    fit = fc.fit(panel.replace(frame=panel.frame.with_columns(y=y)), 1)

    assert fit.report()["status"].to_list() == ["fitted", "fallback"]
    assert fit.report()["reason"][1] == "negative inputs"
    assert fit.predict()["pred"].to_list() == [3, 5]


def test_local_model_cannot_return_keys_in_state(panel):
    class BadState(Last):
        def fit(self, y, X, **kwargs):
            return {"id": 5}

    with pytest.raises(ValueError, match="without key columns"):
        zk.Forecaster({"bad": BadState()}).fit(panel, 1)


def test_local_prediction_needs_one_row_per_step(panel):
    class OneRow(Last):
        def predict(self, state, X, **kwargs):
            return pl.DataFrame({"pred": [5.0]})

    with pytest.raises(ValueError, match="h rows"):
        zk.Forecaster({"bad": OneRow()}).forecast(panel, 2)


def test_local_prediction_must_include_requested_quantiles(panel):
    fc = zk.Forecaster({"last": Last()})

    with pytest.raises(ValueError, match=r"q0\.1"):
        fc.forecast(panel, 2, [0.1])


@pytest.mark.parametrize(
    "output, error",
    [
        pytest.param(lambda fit: fit.sample(3), "conformal", id="sample"),
        pytest.param(zk.Fitted.insample, "one-step", id="insample"),
        pytest.param(zk.Fitted.importance, "importance", id="importance"),
        pytest.param(zk.Fitted.components, "components", id="components"),
    ],
)
def test_unsupported_local_model_outputs(panel, output, error):
    fit = zk.Forecaster({"last": Last()}).fit(panel, 2)

    with pytest.raises(ValueError, match=error):
        output(fit)


def test_log_smearing_corrects_the_forecast(panel):
    model = zk.models.Naive(transforms=[zk.transforms.log1p(bias="smearing")])
    fit = zk.Forecaster({"naive": model}).fit(panel, 2)

    pred = fit.predict()

    factor = fit.state["naive.log1p"]["smearing"].item()
    assert factor > 1
    assert pred["pred"][0] == pytest.approx(4 * factor - 1)


@pytest.mark.parametrize("by", [None, "id"])
def test_zero_variance_is_reported(panel, by):
    fixed = panel.replace(frame=panel.frame.with_columns(y=pl.lit(2.0)))
    model = zk.models.Naive(transforms=[zk.transforms.scale(by=by)])

    fit = zk.Forecaster({"level": model}).fit(fixed, 2)

    assert fit.report()["reason"].str.contains("zero variance").all()
    assert fit.predict()["pred"].to_list() == [2.0] * 4


@pytest.mark.parametrize(
    "model, seeds, reason",
    [
        pytest.param(zk.models.Naive(), 0, "one seed", id="empty-bag"),
        pytest.param(zk.models.Naive(), 1, "seed", id="deterministic-model"),
        pytest.param(zk.models.Direct(Average()), 1, "random_state", id="no-random-state"),
    ],
)
def test_bag_seed_contract(panel, model, seeds, reason):
    bag = zk.models.Bag(model)

    with pytest.raises(ValueError, match=reason):
        zk.Forecaster({"bag": bag.replace(seeds=seeds)}).fit(panel, 2)


def test_neural_bag(panel):
    pytest.importorskip("torch")
    pytest.importorskip("lightning")
    model = zk.models.MLP(
        context=5, max_updates=1, device="cpu", loss="normal", hidden_size=8, batch_size=4
    )
    bag = zk.Forecaster({"bag": zk.models.Bag(model, seeds=(12, 13))}).fit(panel, 2)
    assert bag.predict().height == 4


def test_hurdle_probability_and_positive_weights(panel):
    sklearn = pytest.importorskip("sklearn.linear_model")
    panel = panel.replace(frame=panel.frame.with_columns(w=pl.lit(1.0)), weight="w")
    model = zk.models.Hurdle(
        sklearn.LogisticRegression(), sklearn.Ridge(), features=[zk.lag("y", 1)]
    )
    fc = zk.Forecaster({"hurdle": model})
    assert fc.forecast(panel, 2)["pred"].is_finite().all()
    zeros = panel.replace(frame=panel.frame.with_columns(y=pl.lit(0.0)))
    assert fc.forecast(zeros, 2)["pred"].sum() == 0


@pytest.fixture
def new_series(panel):
    return panel.replace(frame=panel.frame.with_columns(id=pl.col("id") + 10))


def test_recursive_sampling_requires_residuals_for_new_series(panel, new_series):
    model = zk.models.Recursive(Average(), features=[zk.lag("y", 1)])
    fc = zk.Forecaster({"recursive": model}, uncertainty=zk.uncertainty.bootstrap(n=5))
    fit = fc.fit(panel, 2)

    with pytest.raises(ValueError, match="no residuals"):
        fit.sample(2, data=new_series)


def test_routes_on_new_data(panel, naive_forecaster):
    other = zk.Forecaster({"mean": zk.models.HistoricAverage()})
    routed = zk.Routed((pl.col("id") == 1, other), default=other).replace(default=naive_forecaster)

    fit = routed.fit(panel, 2)

    assert zk.explain(routed, panel, h=2).height == 2
    assert fit.report()["model"].to_list() == ["mean", "last"]
    assert_frame_equal(fit.predict(data=panel), fit.predict())
    assert fit.sample(2).height == 8
    assert fit.insample().height == 28


def build_average(trial):
    return zk.Forecaster({"avg": zk.models.WindowAverage(trial.suggest_int("w", 1, 3))})


def test_tuning_logs_every_trial(panel):
    pytest.importorskip("optuna")
    log = []

    result = zk.tune(
        build_average,
        panel,
        zk.splits.holdout(2),
        [zk.metrics.mae(), zk.metrics.mse()],
        2,
        log=lambda study, trial: log.append(trial.number),
    )

    assert log == [0, 1]
    assert result.pareto


def test_pruned_trial_is_reported(panel):
    optuna = pytest.importorskip("optuna")
    pruner = optuna.pruners.ThresholdPruner(upper=-1)

    result = zk.tune(build_average, panel, zk.splits.holdout(2), zk.metrics.mae(), 1, pruner=pruner)

    assert result.trials["state"].item() == "PRUNED"


def test_sampling_requires_shared_dates(panel, naive_forecaster):
    apart = panel.replace(
        frame=panel.frame.with_columns(t=pl.col("t") + 100 * pl.col("id")),
        known=(),
        cutoff="series",
    )
    fit = naive_forecaster.fit(apart, 2)

    with pytest.raises(ValueError, match="common residual dates"):
        fit.sample(3)
    assert fit.sample(3, dependence="independent").height == 12


def test_constant_history_has_no_sampling_variation(panel, naive_forecaster):
    fixed = panel.replace(frame=panel.frame.with_columns(y=pl.lit(7.0)))
    fit = naive_forecaster.fit(fixed, 2)

    samples = fit.sample(2, errors="t")

    assert samples["pred"].to_list() == [7.0] * 8


@pytest.mark.parametrize(
    "method, error",
    [
        pytest.param(zk.uncertainty.native(), "complete backtest", id="native"),
        pytest.param(zk.uncertainty.conformal(cv=4), "lacks conformal", id="conformal"),
    ],
)
def test_sampling_rejects_new_series_without_errors(
    panel, new_series, direct_forecaster, method, error
):
    fit = direct_forecaster.replace(uncertainty=method).fit(panel, 2)

    with pytest.raises(ValueError, match=error):
        fit.sample(3, data=new_series)


def test_backtest_sampling_needs_history(panel, direct_forecaster):
    fit = direct_forecaster.fit(panel.as_of(2), 2)

    with pytest.raises(ValueError, match="enough history"):
        fit.sample(3)


@pytest.mark.parametrize(
    "method, error",
    [
        pytest.param(zk.uncertainty.native(), "complete residual paths", id="native"),
        pytest.param(zk.uncertainty.conformal(cv=4), "one complete error path", id="conformal"),
    ],
)
def test_sampling_rejects_incomplete_residual_paths(panel, direct_forecaster, method, error):
    # Each two-step fold misses one target.
    available = ~pl.col("t").is_in([6, 9, 10, 13])
    holes = panel.replace(frame=panel.frame.with_columns(y=pl.when(available).then(pl.col("y"))))
    fit = direct_forecaster.replace(uncertainty=method).fit(holes, 2)

    with pytest.raises(ValueError, match=error):
        fit.sample(3, dependence="independent")
