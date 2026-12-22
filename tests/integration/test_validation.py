"""Invalid model combinations and forecast requests."""

import polars as pl
import pytest

import zukunft as zk


@pytest.mark.parametrize("same", [True, False], ids=["equivalent", "different"])
def test_expression_equality_returns_a_boolean(same):
    censor = zk.preprocessing.censor(when=pl.col("y") < 0)
    condition = pl.col("y") < 0 if same else pl.col("y") > 0

    assert (censor == censor.replace(when=condition)) is same


@pytest.mark.parametrize(
    "models, error",
    [
        ({}, "at least one"),
        ({"a": zk.models.Naive(transforms=[zk.transforms.scale()] * 2)}, "distinct transform"),
        ({"a": zk.models.Naive(transforms=[zk.transforms.diff()])}, "diff"),
        ({"a": zk.models.Ensemble("a")}, "circular"),
        ({"a": zk.models.Ensemble("b")}, "unknown ensemble member"),
    ],
    ids=["empty", "duplicate-transform", "native-diff", "cycle", "unknown-member"],
)
def test_invalid_model_configuration(models, error):
    with pytest.raises(ValueError, match=error):
        zk.Forecaster(models)


def test_duplicate_ensemble_members():
    with pytest.raises(ValueError, match="distinct"):
        zk.models.Ensemble("a", "a")


@pytest.mark.parametrize("setting, value", [("method", "oops"), ("trim", 0.6)])
def test_invalid_ensemble_settings(setting, value):
    with pytest.raises(ValueError, match=setting):
        zk.models.Ensemble("a").replace(**{setting: value})


@pytest.mark.parametrize(
    "model, method, error",
    [
        (zk.models.Naive(), zk.uncertainty.quantile_regression(), "requires Direct"),
        (zk.models.MLP(), zk.uncertainty.bootstrap(), "bootstrap"),
    ],
    ids=["naive-quantile-regression", "mlp-bootstrap"],
)
def test_incompatible_uncertainty_method(model, method, error):
    with pytest.raises(ValueError, match=error):
        zk.Forecaster({"model": model}, uncertainty=method)


@pytest.mark.parametrize(
    "stage, error",
    [(zk.transforms.scale(by="absent"), "by="), (zk.transforms.scale(on="t"), "keys or time")],
    ids=["missing-group", "scale-time"],
)
def test_explain_rejects_invalid_transform_columns(trend_panel, stage, error):
    forecaster = zk.Forecaster({"last": zk.models.Naive(transforms=[stage])})

    with pytest.raises(ValueError, match=error):
        zk.explain(forecaster, trend_panel, 2)


def test_explain_requires_a_known_calibration_group(naive, trend_panel):
    forecaster = naive.replace(uncertainty=zk.uncertainty.conformal(by="oops"))

    with pytest.raises(ValueError, match="conformal"):
        zk.explain(forecaster, trend_panel, 2)


def test_explain_requires_matching_hierarchy(naive, price_panel):
    reconcile = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]))

    with pytest.raises(ValueError, match="same hierarchy"):
        zk.explain(naive.replace(adjustments=[reconcile]), price_panel, 2)


def test_explain_requires_a_known_ensemble_group(price_panel):
    models = {"last": zk.models.Naive(), "blend": zk.models.Ensemble("last", by="unknown")}

    with pytest.raises(ValueError, match="by="):
        zk.explain(zk.Forecaster(models), price_panel, 2)


def test_regressor_must_be_declared_as_known(price_panel):
    model = zk.models.ARIMA(known=["absent"])

    with pytest.raises(ValueError, match=r"panel\.known"):
        zk.Forecaster({"regression": model}).fit(price_panel, 2)


def test_quantile_loss_requires_quantiles(trend_panel):
    model = zk.models.MLP(loss="quantile", max_updates=1)

    with pytest.raises(ValueError, match="quantiles"):
        zk.Forecaster({"mlp": model}).fit(trend_panel, 2)


def test_fit_rejects_colliding_quantile_names(naive, trend_panel):
    with pytest.raises(ValueError, match="quantiles"):
        naive.fit(trend_panel, 2, [0.5, 0.50001])


def test_bootstrap_requires_positive_sample_count():
    with pytest.raises(ValueError, match="bootstrap"):
        zk.uncertainty.bootstrap(0)


def test_coverage_requires_ordered_quantiles():
    with pytest.raises(ValueError, match="lower quantile"):
        zk.metrics.coverage(0.8, 0.2)


def test_reconciliation_must_be_last(naive):
    reconcile = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]))

    with pytest.raises(ValueError, match="last adjustment"):
        naive.replace(adjustments=[reconcile, zk.adjustments.clip(lower=3)])


def test_clip_requires_ordered_bounds():
    with pytest.raises(ValueError, match="upper"):
        zk.adjustments.clip(lower=3).replace(upper=2)


def test_multiplier_requires_calibration():
    with pytest.raises(ValueError, match="fitted state"):
        zk.adjustments.multiplier().apply(pl.DataFrame())


def test_recency_requires_positive_half_life():
    with pytest.raises(ValueError, match="half_life"):
        zk.recency(0)


def test_fit_requires_positive_horizon(naive, trend_panel):
    with pytest.raises(ValueError, match="at least one step"):
        naive.fit(trend_panel, 0)


def test_selection_cannot_depend_on_target(naive, trend_panel):
    fitted = naive.fit(trend_panel, 2)

    with pytest.raises(ValueError, match="where"):
        fitted.predict(where=pl.col("y") > 0)
