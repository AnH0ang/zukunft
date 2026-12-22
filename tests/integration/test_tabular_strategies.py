"""Estimator contracts on panels with overlapping histories."""

import sys

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.models.tabular import Direct, MultiOutput, Recursive


class NextValue:
    """Add the forecast step to the first feature."""

    def fit(self, X, y, **kwargs):
        self.y = y

    def predict(self, X):
        if self.y.ndim == 2:
            return X[:, :1] + np.arange(1, self.y.shape[1] + 1)
        return X[:, 0] + 1


@pytest.fixture
def panel():
    times = list(range(10)) * 2
    frame = pl.DataFrame(
        {"s": ["b"] * 10 + ["a"] * 10, "t": times, "y": times, "w": 1, "obs": range(20)}
    )
    return zk.Panel(
        frame.reverse(), keys="s", time="t", target="y", freq="1i", observed="obs", weight="w"
    )


@pytest.fixture
def recursive():
    return Recursive(NextValue(), features=[zk.lag("y", 1)])


@pytest.fixture
def direct():
    return Direct(NextValue(), features=[zk.lag("y", 1)])


def test_multioutput_reports_coefficients_for_each_horizon(panel):
    class Coefficients(NextValue):
        def fit(self, X, y, **kwargs):
            super().fit(X, y, **kwargs)
            self.coef_ = np.arange(1, y.shape[1] + 1)[:, None]

    lag = zk.lag("y", 1)
    models = {
        "linear": MultiOutput(Coefficients(), features=[lag]),
        "other": Direct(NextValue(), features=[lag]),
    }
    fit = zk.Forecaster(models).fit(panel, 2)

    importance = fit.importance()

    assert importance.select("model", "step", "importance").rows() == [
        ("linear", 1, 1.0),
        ("linear", 2, 2.0),
    ]


def test_recursive_rolling_mean_includes_previous_predictions(panel):
    panel = panel.replace(frame=panel.frame.with_columns(y=pl.col("y") * 0.1))
    # A user feature can share its name with the recursive window's internal index.
    mean = zk.lag("y", 1).rolling_mean(2).alias("_zk_slot")
    model = Recursive(NextValue(), features=[mean], lookback=2)

    result = model.fit(panel, 3).predict(panel.extend(3), 3)

    assert result["pred"].to_list() == pytest.approx([1.85, 2.375, 3.1125] * 2)


def test_recursive_samples_feed_errors_into_the_next_step(panel, recursive):
    # The series grows by two, but NextValue adds one. Each residual is one.
    panel = panel.replace(frame=panel.frame.with_columns(y=2 * pl.col("t")))
    fit = zk.Forecaster({"recursive": recursive}).fit(panel, 2)

    path = fit.sample(1)

    assert path["pred"].to_list() == [20, 22] * 2


def test_recursive_window_on_expanding_folds(panel, recursive):
    panel = panel.replace(frame=panel.frame.sort("s", "t").collect())
    fc = zk.Forecaster({"a": recursive.replace(lookback=2)})

    result = zk.backtest(fc, panel, zk.splits.expanding(h=2, folds=2))

    assert result["pred"].to_list() == [6, 7, 8, 9] * 2


def test_recursive_predictions_follow_available_times(panel, recursive):
    future = panel.extend(3)
    sparse = future.replace(frame=future.frame.filter(pl.col("t") != 11))

    result = recursive.fit(panel, 3).predict(sparse, 3)

    assert result.select("t", "pred").rows() == [(10, 10), (12, 11)] * 2


def test_recursive_average_across_series(panel):
    panel = panel.replace(frame=panel.frame.with_columns(y=pl.col("obs")))
    mean = zk.across(zk.lag("y", 1).mean().alias("mean"))
    model = Recursive(NextValue(), features=[mean])

    result = model.fit(panel, 3).predict(panel.extend(3), 3)

    assert result["pred"].to_list() == [15, 16, 17] * 2


def test_observed_hold_retains_cutoff_past_lookback(panel):
    model = Recursive(NextValue(), features=[zk.lag("obs", 1)], observed="hold", lookback=2)

    result = model.fit(panel, 4).predict(panel.extend(4), 4)

    assert result["pred"].to_list() == [20] * 4 + [10] * 4


def test_pooled_predictions_follow_each_series_origin(panel, recursive):
    frame = panel.frame.filter((pl.col("s") == "b") | (pl.col("t") < 7))
    panel = panel.replace(frame=frame.with_columns(y=pl.col("obs")))
    model = recursive.replace(by="s", min_series=2)

    fitted = model.fit(panel, 3)

    assert len(fitted.models) == 1
    assert fitted.predict(panel.extend(3), 3)["pred"].to_list() == [17, 18, 19, 10, 11, 12]


def test_masked_history_keeps_lags_and_weights_aligned(panel, direct):
    model = direct.replace(history=4, weight=pl.col("t"))
    fc = zk.Forecaster({"a": model}, preprocessing=[zk.preprocessing.mask(7, 7)])

    train = fc.training_frame(panel, model="a").collect()

    assert train.select("y_lag1", "y", "_zk_weight").rows() == [(5, 6, 6), (7, 8, 8), (8, 9, 9)] * 2


@pytest.fixture
def events(panel):
    frame = panel.frame.with_columns(event=pl.col("t"))
    return panel.replace(frame=frame, known="event").as_of(5)


def test_multioutput_limits_known_values_to_requested_horizon(events):
    peak = pl.col("event").max().alias("peak")
    model = MultiOutput(NextValue(), features=[peak], exclude=["event"])
    fitted = model.fit(events, 3)

    result = fitted.predict(events, 2)

    assert result["pred"].to_list() == [8, 9] * 2


def test_updating_known_values_leaves_the_original_forecast_intact(events):
    changed = events.replace(frame=events.frame.with_columns(event=pl.col("event") + 10))
    peak = pl.col("event").max().alias("peak")
    model = Direct(NextValue(), features=[peak], exclude=["event"], steps=[1, 3])
    fitted = model.fit(events, 3)

    result = fitted.predict(changed, 3)

    assert result.select("t", "pred").rows() == [(6, 19), (8, 19)] * 2
    assert fitted.predict(events, 3)["pred"].to_list() == [9] * 4


def test_recursive_training_only_sees_history(events):
    model = Recursive(NextValue(), features=[pl.col("event").max().alias("peak")])

    frame = model.training_frame(events, h=3).collect()

    assert frame["peak"].to_list() == [5] * 12


def test_unseen_categories_are_reported(panel):
    frame = panel.frame.with_columns(region=pl.col("s").cast(pl.Categorical))
    train = panel.replace(frame=frame, static="region")
    region = pl.col("s").replace({"a": "new"}).cast(pl.Categorical)
    updated = train.replace(frame=frame.with_columns(region=region))
    fitted = zk.Forecaster({"a": Direct(NextValue())}).fit(train, 1)

    result = fitted.predict(data=updated)

    assert result["pred"].is_nan().to_list() == [True, False]
    assert fitted.report().select("s", "unseen").rows() == [("a", 1), ("b", 0)]


def test_empty_one_hot_encoding(panel):
    frame = panel.frame.with_columns(brand=pl.lit(None, dtype=pl.String))
    model = Direct(NextValue(), dropna=False)

    with pytest.raises(ValueError, match="no inputs"):
        model.fit(panel.replace(frame=frame, static="brand"), 1)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        pytest.param({"steps": []}, "unique", id="empty-steps"),
        pytest.param({"block": 0}, "positive", id="empty-block"),
        pytest.param({"monotone": {"a": 1}}, "supported estimator", id="unsupported-monotone"),
    ],
)
def test_invalid_direct_options(kwargs, error):
    with pytest.raises(ValueError, match=error):
        Direct(NextValue(), **kwargs)


def test_estimator_requires_fit_and_predict():
    with pytest.raises(TypeError, match="fit and predict"):
        Direct(object())


@pytest.mark.parametrize(
    "kwargs,error",
    [
        pytest.param({"features": []}, "no inputs", id="empty-features"),
        pytest.param({"by": ["obs"]}, "key or static", id="group-by-observed"),
        pytest.param({"exclude": ["missing"]}, "Unknown excluded", id="unknown-column"),
        pytest.param({"history": 0}, "one or more steps", id="empty-history"),
        pytest.param({"steps": [3]}, "inside h", id="step-beyond-horizon"),
        pytest.param({"features": [zk.lag("y", 20)]}, "No training rows", id="lag-beyond-history"),
    ],
)
def test_invalid_training_plans(panel, direct, kwargs, error):
    model = direct.replace(**kwargs)

    with pytest.raises(ValueError, match=error):
        model.fit(panel, 2)


def test_training_step_must_be_positive(panel, direct):
    with pytest.raises(ValueError, match="step must"):
        direct.training_frame(panel, step=0)


def test_multioutput_rejects_quantile_training(panel):
    model = MultiOutput(NextValue(), features=[zk.lag("y", 1)])

    with pytest.raises(ValueError, match="Direct"):
        model.fit(panel, 2, [0.25])


@pytest.mark.parametrize(
    "h,quantiles,error",
    [
        pytest.param(4, [], "exceeds", id="longer-horizon"),
        pytest.param(1, [], "No requested", id="no-matching-step"),
        pytest.param(2, [0.5], "not fitted", id="untrained-quantile"),
    ],
)
def test_untrained_forecast_requests(panel, direct, h, quantiles, error):
    fitted = direct.replace(steps=[2, 3]).fit(panel, 3)

    with pytest.raises(ValueError, match=error):
        fitted.predict(panel.extend(h), h, quantiles)


@pytest.mark.parametrize("kind", [Recursive, MultiOutput])
def test_predictions_reject_new_groups(panel, kind):
    model = kind(NextValue(), features=[zk.lag("y", 1)], by="s")
    fitted = model.fit(panel, 3)
    other = panel.replace(frame=panel.frame.with_columns(pl.col("s") + "_new"))

    with pytest.raises(ValueError, match="No fitted estimator"):
        fitted.predict(other.extend(3), 3)


def test_recursive_lookback_must_cover_lag(panel):
    model = Recursive(NextValue(), features=[zk.lag("y", 3)], lookback=2)

    with pytest.raises(ValueError, match="lookback"):
        model.fit(panel, 3)


def test_recursive_observed_lags_require_hold(panel):
    model = Recursive(NextValue(), features=[zk.lag("obs", 1)])

    with pytest.raises(ValueError, match="hold"):
        model.inputs(panel)


def test_multioutput_requires_vector_predictions(panel):
    class Scalar(NextValue):
        def predict(self, X):
            return X[:, 0]

    fitted = MultiOutput(Scalar(), features=[zk.lag("y", 1)]).fit(panel, 3)

    with pytest.raises(ValueError, match="predict 3 values"):
        fitted.predict(panel.extend(3), 3)


def test_recursive_requires_one_prediction_per_series(panel):
    class Incomplete(NextValue):
        def predict(self, X):
            return np.zeros(len(X) - 1)

    fitted = Recursive(Incomplete(), features=[pl.col("t").alias("tick")]).fit(panel, 3)

    with pytest.raises(ValueError, match="one prediction per series"):
        fitted.predict(panel.extend(3), 3)


def test_recursive_prediction_rejects_nonfinite_features(panel):
    score = pl.when(pl.col("t") > 9).then(float("inf")).otherwise(zk.lag("y", 1))
    fitted = Recursive(NextValue(), features=[score.alias("score")]).fit(panel, 3)

    with pytest.raises(ValueError, match="not finite"):
        fitted.predict(panel.extend(3), 3)


def lightgbm():
    lgb = pytest.importorskip("lightgbm")
    return lgb.LGBMRegressor(n_estimators=5, n_jobs=1, min_child_samples=2, verbosity=-1)


def catboost():
    cb = pytest.importorskip("catboost")
    return cb.CatBoostRegressor(iterations=5, thread_count=1, depth=2)


def xgboost():
    xgb = pytest.importorskip("xgboost")
    return xgb.XGBRegressor(n_estimators=5, n_jobs=1, max_depth=2)


def hist_gradient_boosting():
    sklearn = pytest.importorskip("sklearn.ensemble")
    return sklearn.HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=2)


@pytest.fixture(params=[lightgbm, catboost, xgboost, hist_gradient_boosting])
def boosting_estimator(request):
    return request.param()


def test_quantile_forecasts_with_categorical_inputs(panel, boosting_estimator):
    panel = panel.replace(frame=panel.frame.with_columns(category=pl.col("s")), static="category")
    model = Direct(
        boosting_estimator,
        features=[zk.lag("y", 1)],
        block="all",
        early_stopping=zk.splits.holdout(2),
    )
    fc = zk.Forecaster({"g": model}, uncertainty=zk.uncertainty.quantile_regression())

    result = fc.forecast(panel, 2, quantiles=[0.1, 0.9])

    assert result["pred"].is_finite().all()
    assert (result["q0.1"] <= result["q0.9"]).all()


def test_monotone_constraints(panel, boosting_estimator):
    model = Direct(boosting_estimator, features=[zk.lag("y", 1)], monotone={"y_lag1": -1})

    history = model.fit(panel, 1).insample()

    assert history.filter(pl.col("s") == "a")["pred"].is_sorted(descending=True)


def test_early_stopping_leaves_a_gap_before_validation(panel):
    sklearn = pytest.importorskip("sklearn.ensemble")

    class RecordRows(sklearn.HistGradientBoostingRegressor):
        def fit(self, X, y, **kwargs):
            self.training = set(y)
            self.validation = set(kwargs["y_val"])

    model = Direct(
        RecordRows(),
        features=[zk.lag("y", 1)],
        early_stopping=zk.splits.holdout(2, gap=2),
        refit_full=False,
    )

    estimator = model.fit(panel, 1).models[1, ()].point

    assert estimator.training == {1, 2, 3, 4, 5}
    assert estimator.validation == {8, 9}


@pytest.mark.parametrize(
    "options,error",
    [
        pytest.param({"monotone": {"x": 1}}, "monotonic_cst", id="monotone"),
        pytest.param(
            {"early_stopping": zk.splits.holdout(3)}, "validation set", id="early-stopping"
        ),
    ],
)
def test_unsupported_ridge_options(options, error):
    linear = pytest.importorskip("sklearn.linear_model")

    with pytest.raises(ValueError, match=error):
        Direct(linear.Ridge(), **options)


@pytest.mark.parametrize(
    "options,error",
    [
        pytest.param({"monotone": {"x": 2}}, "monotone values", id="invalid-direction"),
        pytest.param({"monotone": {"x": 1}}, "columns received", id="unknown-column"),
        pytest.param(
            {"early_stopping": zk.splits.holdout(30)}, "shorten the holdout", id="long-holdout"
        ),
    ],
)
def test_invalid_boosting_options(panel, options, error):
    model = Direct(hist_gradient_boosting(), features=[zk.lag("y", 1)])

    with pytest.raises(ValueError, match=error):
        model.replace(**options).fit(panel, 2)


def test_ridge_does_not_support_quantile_regression(panel):
    linear = pytest.importorskip("sklearn.linear_model")
    model = Direct(linear.Ridge(), features=[zk.lag("y", 1)])

    with pytest.raises(ValueError, match="quantile objective"):
        model.fit(panel, 1, [0.5])


def test_catboost_without_sklearn(panel, monkeypatch):
    model = Direct(catboost(), features=[zk.lag("y", 1)])
    monkeypatch.setitem(sys.modules, "sklearn.base", None)

    result = model.fit(panel, 1).predict(panel.extend(1), 1)

    assert result["pred"].is_finite().all()


def test_lightgbm_honors_predict_override(panel):
    lgb = pytest.importorskip("lightgbm")

    class Constant(lgb.LGBMRegressor):
        def predict(self, X):
            return np.full(len(X), 42.0)

    model = Recursive(Constant(n_jobs=1, n_estimators=2, verbosity=-1), features=[zk.lag("y", 1)])

    result = model.fit(panel, 1).predict(panel.extend(1), 1)

    assert result["pred"].to_list() == [42, 42]


@pytest.fixture
def recursive_lightgbm():
    return Recursive(lightgbm(), features=zk.lags("y", 1, 2))


def test_native_lightgbm_matches_sklearn_trees(panel, recursive_lightgbm):
    panel = panel.replace(weight=None)
    # Gain importance uses the sklearn wrapper and should produce the same trees.
    wrapper = recursive_lightgbm.replace(estimator=lightgbm().set_params(importance_type="gain"))
    expected = wrapper.fit(panel, 3).models[1, ()].point.booster_

    booster = recursive_lightgbm.fit(panel, 3).models[1, ()].point.booster_

    assert booster.params == expected.params
    assert booster.model_to_string() == expected.model_to_string()


def test_recursive_lightgbm_roundtrip(panel, recursive_lightgbm, tmp_path):
    fitted = zk.Forecaster({"g": recursive_lightgbm}).fit(panel.replace(weight=None), 3)

    fitted.save(tmp_path)
    restored = zk.load(tmp_path)

    assert_frame_equal(restored.predict(), fitted.predict(), check_exact=True)
    assert_frame_equal(restored.importance(), fitted.importance(), check_exact=True)
