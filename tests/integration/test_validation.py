"""Validation of model settings, forecast requests and backtest cutoffs."""

import polars as pl
import pytest

import zukunft as zk


@pytest.fixture
def panel():
    frame = pl.DataFrame({"id": range(3)}).join(pl.DataFrame({"time": range(16)}), how="cross")
    values = pl.col("id") * 100 + pl.col("time")
    return zk.Panel(frame.with_columns(y=values), keys="id", time="time", target="y", freq="1i")


def test_comparing_expressions_returns_booleans():
    censored = zk.preprocessing.censor(when=pl.col("y") < 0)

    assert (censored == censored.replace(when=pl.col("y") < 0)) is True
    assert (censored == censored.replace(when=pl.col("y") > 0)) is False


def test_custom_cutoffs_mask_by_key(panel, naive_forecaster):
    cuts = pl.DataFrame({"id": [0, 1, 2], "fold": [5] * 3, "cutoff": [10, 11, 12]})

    pred = zk.backtest(naive_forecaster, panel, cuts.lazy(), h=1)

    assert pred.select("cutoff", "time", "pred").rows() == [
        (10, 11, 10),
        (11, 12, 111),
        (12, 13, 212),
    ]


@pytest.mark.parametrize(
    "cv", [2, pl.DataFrame({"fold": [0], "cutoff": [10]})], ids=["fold-count", "cutoffs"]
)
def test_backtest_requires_a_horizon(panel, naive_forecaster, cv):
    with pytest.raises(ValueError, match="h="):
        zk.backtest(naive_forecaster, panel, cv)


def test_per_series_cutoffs_require_a_local_model(panel):
    cuts = pl.DataFrame({"id": [0, 1, 2], "fold": [0] * 3, "cutoff": [10, 11, 12]})
    fc = zk.Forecaster({"mlp": zk.models.MLP()})

    with pytest.raises(ValueError, match="local"):
        zk.backtest(fc, panel, cuts, h=2)


def test_backtest_rejects_zero_refit_interval(panel, naive_forecaster):
    with pytest.raises(ValueError, match="refit"):
        zk.backtest(naive_forecaster, panel, 2, h=2, refit=0)


def test_expanding_requires_positive_horizon():
    with pytest.raises(ValueError, match="positive"):
        zk.splits.expanding(0, 3)


def test_holdout_requires_observations(panel):
    empty = panel.replace(frame=panel.frame.head(0))

    with pytest.raises(ValueError, match="at least one target"):
        zk.splits.holdout(1).cutoffs(empty)


def calibrate(panel, *, transfer=False):
    method = zk.uncertainty.conformal(cv=5, by="id", transfer=transfer)
    source = panel.replace(frame=panel.frame.filter(pl.col("id") != 1))
    fc = zk.Forecaster({"constant": zk.models.Constant(5)}, uncertainty=method)
    return fc.fit(source, 2, [0.2, 0.8])


def test_conformal_rejects_unseen_series(panel):
    calibrated = calibrate(panel)

    with pytest.raises(ValueError, match="transfer"):
        calibrated.predict(data=panel)


def test_conformal_transfer_uses_pooled_scores(panel):
    fit = calibrate(panel, transfer=True)

    pred = fit.predict(data=panel)

    assert pred.filter(id=1)["q0.2"].is_finite().to_list() == [True, True]
    assert fit.sample(4, data=panel).height == 24


def test_conformal_rejects_a_longer_horizon(panel):
    calibrated = calibrate(panel)

    with pytest.raises(ValueError, match="larger fit horizon"):
        calibrated.predict(h=3)
    with pytest.raises(ValueError, match="larger fit horizon"):
        calibrated.sample(2, h=3)


def test_training_frame_applies_transforms(panel):
    model = zk.models.Naive(transforms=[zk.transforms.scale(by="id")])
    fc = zk.Forecaster({"scaled": model})

    train = fc.training_frame(panel, "scaled").collect()

    assert train["y"].mean() == pytest.approx(0, abs=1e-10)


@pytest.mark.parametrize("method", ["median", "trimmed"])
def test_robust_ensemble_ignores_extremes(panel, method):
    fc = zk.Forecaster(
        {
            "low": zk.models.Constant(-2),
            "middle": zk.models.Constant(5),
            "high": zk.models.Constant(20000),
            "blend": zk.models.Ensemble("low", "middle", "high", method=method, trim=0.4),
        }
    )

    pred = fc.forecast(panel, 1)

    assert pred.filter(model="blend")["pred"].to_list() == [5, 5, 5]


def test_ensemble_has_no_training_frame(panel):
    fc = zk.Forecaster({"last": zk.models.Naive(), "blend": zk.models.Ensemble("last")})

    with pytest.raises(ValueError, match="no training frame"):
        fc.training_frame(panel, "blend")


@pytest.mark.parametrize(
    "models, error",
    [
        ({}, "at least one"),
        ({"a": zk.models.Naive(transforms=[zk.transforms.scale()] * 2)}, "distinct transform"),
        ({"a": zk.models.Naive(transforms=[zk.transforms.diff()])}, "diff"),
        ({"a": zk.models.Ensemble("a")}, "circular"),
        ({"a": zk.models.Ensemble("b")}, "unknown ensemble member"),
    ],
    ids=["empty", "duplicate-transform", "diff", "cycle", "unknown-member"],
)
def test_invalid_model_configuration(models, error):
    with pytest.raises(ValueError, match=error):
        zk.Forecaster(models)


def test_ensemble_requires_distinct_members():
    with pytest.raises(ValueError, match="distinct"):
        zk.models.Ensemble("a", "a")


@pytest.mark.parametrize("option, value", [("method", "oops"), ("trim", 0.6)])
def test_ensemble_validates_replacements(option, value):
    ensemble = zk.models.Ensemble("a")

    with pytest.raises(ValueError, match=option):
        ensemble.replace(**{option: value})


@pytest.mark.parametrize(
    "model, uncertainty, error",
    [
        (zk.models.Naive(), zk.uncertainty.quantile_regression(), "requires Direct"),
        (zk.models.MLP(), zk.uncertainty.bootstrap(), "bootstrap"),
    ],
    ids=["naive-quantile-regression", "mlp-bootstrap"],
)
def test_incompatible_uncertainty_methods(model, uncertainty, error):
    with pytest.raises(ValueError, match=error):
        zk.Forecaster({"model": model}, uncertainty=uncertainty)


def test_bootstrap_requires_positive_sample_count():
    with pytest.raises(ValueError, match="bootstrap"):
        zk.uncertainty.bootstrap(0)


def test_coverage_requires_ordered_quantiles():
    with pytest.raises(ValueError, match="lower quantile"):
        zk.metrics.coverage(0.8, 0.2)


def test_reconciliation_must_be_the_last_adjustment(naive_forecaster):
    reconcile = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]))
    clip = zk.adjustments.clip(lower=3)

    with pytest.raises(ValueError, match="last adjustment"):
        naive_forecaster.replace(adjustments=[reconcile, clip])


def test_clip_rejects_reversed_bounds():
    clip = zk.adjustments.clip(lower=3)

    with pytest.raises(ValueError, match="upper"):
        clip.replace(upper=2)


def test_multiplier_requires_fitted_state():
    with pytest.raises(ValueError, match="fitted state"):
        zk.adjustments.multiplier().apply(pl.DataFrame())


@pytest.mark.parametrize("context, h", [(0, 2), (2, 0)], ids=["zero-context", "zero-horizon"])
def test_windows_require_positive_lengths(panel, context, h):
    batch = zk.Batch(panel.frame.collect(), panel.roles)

    with pytest.raises(ValueError, match="positive context"):
        batch.windows(context, h)


def test_recency_requires_positive_half_life():
    with pytest.raises(ValueError, match="half_life"):
        zk.recency(0)


def test_fit_rejects_empty_horizon(panel, naive_forecaster):
    with pytest.raises(ValueError, match="at least one step"):
        naive_forecaster.fit(panel, 0)


def test_invalid_batch_size(panel, naive_forecaster, monkeypatch):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "0")

    with pytest.raises(ValueError, match="ZUKUNFT_BATCH_SIZE"):
        naive_forecaster.fit(panel, 2)


@pytest.fixture
def fitted(panel, naive_forecaster):
    return naive_forecaster.fit(panel, 2)


def test_selection_cannot_depend_on_target(fitted):
    with pytest.raises(ValueError, match="where"):
        fitted.predict(where=pl.col("y") > 0)


@pytest.mark.parametrize(
    "options, error",
    [
        pytest.param({"n": 0}, "positive n", id="zero-samples"),
        pytest.param({"n": 2, "errors": "abc"}, "distribution", id="unknown-distribution"),
    ],
)
def test_invalid_sampling_requests(fitted, options, error):
    with pytest.raises(ValueError, match=error):
        fitted.sample(**options)


@pytest.fixture
def backtest(panel, naive_forecaster):
    return zk.backtest(naive_forecaster, panel, 1, h=2)


@pytest.mark.parametrize(
    "metrics, error",
    [
        pytest.param(
            zk.metrics.pinball(),
            pytest.raises(ValueError, match="quantile"),
            id="missing-quantiles",
        ),
        pytest.param(["mae"], pytest.raises(TypeError, match="Metric"), id="metric-name"),
    ],
)
def test_evaluate_rejects_invalid_metrics(backtest, metrics, error):
    with error:
        zk.evaluate(backtest, metrics)


def test_weights_reject_unknown_method(backtest):
    with pytest.raises(ValueError, match="inverse_error"):
        zk.weights(backtest, zk.metrics.mae(), method="median")


def test_override_requires_identifying_columns(backtest):
    with pytest.raises(ValueError, match="identifying columns"):
        zk.override(backtest, pl.DataFrame({"y": [1]}))
