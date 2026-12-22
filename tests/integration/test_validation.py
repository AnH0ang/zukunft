"""Validation of model settings, forecast requests and backtest cutoffs."""

import polars as pl
import pytest

import zukunft as zk


@pytest.fixture
def panel():
    frame = pl.DataFrame({"id": range(3)}).join(pl.DataFrame({"time": range(16)}), how="cross")
    values = pl.col("id") * 100 + pl.col("time")
    return zk.Panel(frame.with_columns(y=values), keys="id", time="time", target="y", freq="1i")


@pytest.fixture
def forecaster():
    return zk.Forecaster({"last": zk.models.Naive()})


def test_comparing_expressions_returns_booleans():
    censored = zk.preprocessing.censor(when=pl.col("y") < 0)

    assert (censored == censored.replace(when=pl.col("y") < 0)) is True
    assert (censored == censored.replace(when=pl.col("y") > 0)) is False


def test_custom_cutoffs_mask_by_key(panel, forecaster):
    cuts = pl.DataFrame({"id": [0, 1, 2], "fold": [5] * 3, "cutoff": [10, 11, 12]})

    pred = zk.backtest(forecaster, panel, cuts.lazy(), h=1)

    assert pred.select("cutoff", "time", "pred").rows() == [
        (10, 11, 10),
        (11, 12, 111),
        (12, 13, 212),
    ]


@pytest.mark.parametrize("cv", [2, pl.DataFrame({"fold": [0], "cutoff": [10]})])
def test_backtest_requires_a_horizon(panel, forecaster, cv):
    with pytest.raises(ValueError, match="h="):
        zk.backtest(forecaster, panel, cv)


def test_per_series_cutoffs_require_a_local_model(panel):
    cuts = pl.DataFrame({"id": [0, 1, 2], "fold": [0] * 3, "cutoff": [10, 11, 12]})
    fc = zk.Forecaster({"mlp": zk.models.MLP()})

    with pytest.raises(ValueError, match="local"):
        zk.backtest(fc, panel, cuts, h=2)


def test_invalid_split_settings(panel, forecaster):
    with pytest.raises(ValueError, match="refit"):
        zk.backtest(forecaster, panel, 2, h=2, refit=0)
    with pytest.raises(ValueError, match="positive"):
        zk.splits.expanding(0, 3)
    with pytest.raises(ValueError, match="at least one target"):
        zk.splits.holdout(1).cutoffs(panel.replace(frame=panel.frame.head(0)))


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
)
def test_invalid_model_configuration(models, error):
    with pytest.raises(ValueError, match=error):
        zk.Forecaster(models)


def test_invalid_ensemble_settings():
    ensemble = zk.models.Ensemble("a")

    with pytest.raises(ValueError, match="distinct"):
        zk.models.Ensemble("a", "a")
    with pytest.raises(ValueError, match="method"):
        ensemble.replace(method="oops")
    with pytest.raises(ValueError, match="trim"):
        ensemble.replace(trim=0.6)


def test_incompatible_uncertainty_methods():
    with pytest.raises(ValueError, match="requires Direct"):
        zk.Forecaster({"last": zk.models.Naive()}, uncertainty=zk.uncertainty.quantile_regression())
    with pytest.raises(ValueError, match="bootstrap"):
        zk.Forecaster({"mlp": zk.models.MLP()}, uncertainty=zk.uncertainty.bootstrap())


def test_invalid_interval_settings():
    with pytest.raises(ValueError, match="bootstrap"):
        zk.uncertainty.bootstrap(0)
    with pytest.raises(ValueError, match="lower quantile"):
        zk.metrics.coverage(0.8, 0.2)


def test_invalid_adjustments(forecaster):
    reconcile = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]))
    clip = zk.adjustments.clip(lower=3)

    with pytest.raises(ValueError, match="last adjustment"):
        forecaster.replace(adjustments=[reconcile, clip])
    with pytest.raises(ValueError, match="upper"):
        clip.replace(upper=2)
    with pytest.raises(ValueError, match="fitted state"):
        zk.adjustments.multiplier().apply(pl.DataFrame())


def test_invalid_history_lengths(panel):
    batch = zk.Batch(panel.frame.collect(), panel.roles)
    with pytest.raises(ValueError, match="positive context"):
        batch.windows(2, 0)
    with pytest.raises(ValueError, match="half_life"):
        zk.recency(0)


def test_fit_rejects_empty_horizon(panel, forecaster):
    with pytest.raises(ValueError, match="at least one step"):
        forecaster.fit(panel, 0)


def test_invalid_batch_size(panel, forecaster, monkeypatch):
    monkeypatch.setenv("ZUKUNFT_BATCH_SIZE", "0")

    with pytest.raises(ValueError, match="ZUKUNFT_BATCH_SIZE"):
        forecaster.fit(panel, 2)


def test_selection_cannot_depend_on_target(panel, forecaster):
    fit = forecaster.fit(panel, 2)

    with pytest.raises(ValueError, match="where"):
        fit.predict(where=pl.col("y") > 0)


def test_invalid_sampling_requests(panel, forecaster):
    fit = forecaster.fit(panel, 2)

    with pytest.raises(ValueError, match="positive n"):
        fit.sample(0)
    with pytest.raises(ValueError, match="distribution"):
        fit.sample(2, errors="abc")


def test_evaluation_errors(panel, forecaster):
    bt = zk.backtest(forecaster, panel, 1, h=2)

    with pytest.raises(ValueError, match="quantile"):
        zk.evaluate(bt, zk.metrics.pinball())
    with pytest.raises(TypeError, match="Metric"):
        zk.evaluate(bt, ["mae"])
    with pytest.raises(ValueError, match="inverse_error"):
        zk.weights(bt, zk.metrics.mae(), method="median")
    with pytest.raises(ValueError, match="identifying columns"):
        zk.override(bt, pl.DataFrame({"y": [1]}))
