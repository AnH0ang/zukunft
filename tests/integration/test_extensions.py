"""Inputs, state and predictions of user-defined forecasting models."""

from types import SimpleNamespace

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


class LastValue:
    capabilities = zk.Capabilities(local=True, quantiles=True)

    def fit(self, y, X, **kwargs):
        if y.min() < 0:
            raise ValueError("negative inputs")
        return {"value": y[-1]}

    def predict(self, state, X, *, h, **kwargs):
        return pl.DataFrame({"pred": [state["value"]] * h})


class KeyInState(LastValue):
    def fit(self, y, X, **kwargs):
        return {"id": 5}


class OneRow(LastValue):
    def predict(self, state, X, **kwargs):
        return pl.DataFrame({"pred": [5.0]})


def test_local_model_predicts_every_future_row():
    zk.testing.check_model(LastValue())


@pytest.mark.parametrize(
    "model, error",
    [(KeyInState(), "without key columns"), (OneRow(), "h rows")],
    ids=["key-in-state", "short-forecast"],
)
def test_invalid_local_model(price_panel, model, error):
    with pytest.raises(ValueError, match=error):
        zk.Forecaster({"custom": model}).forecast(price_panel, 2)


def test_local_prediction_requires_requested_quantiles(price_panel):
    forecaster = zk.Forecaster({"last": LastValue()})

    with pytest.raises(ValueError, match=r"q0\.1"):
        forecaster.forecast(price_panel, 2, [0.1])


def test_extension_can_require_the_fitted_horizon(trend_panel):
    class FixedHorizon(LastValue):
        capabilities = zk.Capabilities(local=True, requires_h=True)

    fitted = zk.Forecaster({"custom": FixedHorizon()}).fit(trend_panel, 2)

    with pytest.raises(ValueError, match="custom"):
        fitted.predict(h=3)


@pytest.mark.parametrize(
    "method, args, error",
    [
        ("sample", (3,), "conformal"),
        ("insample", (), "one-step"),
        ("importance", (), "importance"),
        ("components", (), "components"),
    ],
    ids=["sample", "insample", "importance", "components"],
)
def test_local_model_without_diagnostics(price_panel, method, args, error):
    fitted = zk.Forecaster({"last": LastValue()}).fit(price_panel, 2)

    with pytest.raises(ValueError, match=error):
        getattr(fitted, method)(*args)


def test_failed_series_does_not_replace_neighboring_fits(trend_panel):
    y = pl.when(pl.col("id") == 1).then(-1).otherwise("y")
    panel = trend_panel.replace(frame=trend_panel.frame.with_columns(y=y))
    forecaster = zk.Forecaster({"last": LastValue()}, fallback=zk.models.Constant(5))

    fitted = forecaster.fit(panel, 1)

    report = fitted.report()
    assert report["status"].to_list() == ["fitted", "fallback", "fitted", "fitted"]
    assert report["reason"][1] == "negative inputs"
    assert fitted.predict()["pred"].to_list() == [28, 5, 84, 112]


def test_inputs_list_supported_roles_in_training_order(price_panel):
    class Extension:
        capabilities = SimpleNamespace(local=True, static=False, known=True, observed=False)

    models = {
        "blend": zk.models.Ensemble("last", "custom"),
        "custom": Extension(),
        "last": zk.models.Naive(),
    }
    panel = price_panel.replace(
        frame=price_panel.frame.with_columns(shop=pl.lit(1), stock=pl.col("y")),
        static="shop",
        observed="stock",
    )

    inputs = zk.Forecaster(models).inputs(panel)

    assert inputs.rows() == [
        ("last", "y", "target"),
        ("custom", "y", "target"),
        ("custom", "price", "known"),
        ("blend", "last", "model"),
        ("blend", "custom", "model"),
    ]


def test_scaled_kernel_respects_series_selection(synthetic):
    kernel = zk.models.kernel(
        fit=lambda y, x: y.last(),
        predict=lambda state, h, x: pl.concat_list([state] * h),
        capabilities=zk.Capabilities(local=True),
    )
    scaled = kernel.replace(transforms=[zk.transforms.scale()])
    fitted = zk.Forecaster({"kernel": scaled}).fit(synthetic.train, 2)

    result = fitted.predict(where=pl.col("id") == 1)

    assert_frame_equal(result, fitted.predict().filter(id=1))


@pytest.mark.parametrize("method", ["predict", "sample"])
def test_new_data_requires_fitted_roles(direct_mean, price_panel, method):
    fitted = direct_mean.fit(price_panel, 2)
    other = price_panel.replace(known=())

    with pytest.raises(ValueError, match="roles"):
        getattr(fitted, method)(2, data=other)


def test_direct_requires_a_native_quantile_method(direct_mean, price_panel):
    with pytest.raises(ValueError, match="native"):
        direct_mean.fit(price_panel, 2, [0.2, 0.8])


def test_multiplier_plan_includes_each_calibration_fold(direct_mean, price_panel):
    forecaster = direct_mean.replace(adjustments=[zk.adjustments.multiplier(cv=3)])

    plan = zk.explain(forecaster, price_panel, 2)

    assert plan.filter(stage="multiplier").height == 3


@pytest.fixture
def quantile_forecaster():
    ensemble = pytest.importorskip("sklearn.ensemble")
    model = zk.models.Direct(ensemble.GradientBoostingRegressor(n_estimators=2))
    return zk.Forecaster({"direct": model}, uncertainty=zk.uncertainty.quantile_regression())


def test_quantile_regression_requires_training_levels(quantile_forecaster, price_panel):
    with pytest.raises(ValueError, match="quantiles="):
        quantile_forecaster.fit(price_panel, 2)


def test_quantile_regression_rejects_untrained_levels(quantile_forecaster, price_panel):
    fitted = quantile_forecaster.fit(price_panel, 2, [0.5])

    with pytest.raises(ValueError, match="fit the requested"):
        fitted.predict(quantiles=[0.2, 0.8])


@pytest.fixture
def hurdle():
    linear = pytest.importorskip("sklearn.linear_model")
    model = zk.models.Hurdle(linear.LogisticRegression(), linear.Ridge(), features=[zk.lag("y", 1)])
    return zk.Forecaster({"hurdle": model})


@pytest.fixture
def weighted(price_panel):
    return price_panel.replace(frame=price_panel.frame.with_columns(w=pl.lit(1.0)), weight="w")


def test_hurdle_fits_weighted_positive_demand(hurdle, weighted):
    result = hurdle.forecast(weighted, 2)

    assert result.height == 4
    assert result["pred"].is_finite().all()


def test_hurdle_handles_all_zero_demand(hurdle, weighted):
    zeros = weighted.replace(frame=weighted.frame.with_columns(y=pl.lit(0.0)))

    result = hurdle.forecast(zeros, 2)

    assert result["pred"].to_list() == [0] * 4
