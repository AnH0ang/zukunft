"""Tabular forecasts on two series with overlapping histories."""

import sys

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft import spaces
from zukunft.models.tabular import Direct, DirRec, MultiOutput, Recursive

LAG = zk.lag("y", 1)
PEAK = pl.col("event").max().alias("peak")
BOOSTING = dict(n_estimators=63, learning_rate=0.08)


class NextValue:
    """Predict one unit above the first feature for each step ahead."""

    def fit(self, X, y, **kwargs):
        self.steps = y.shape[1] if y.ndim == 2 else None

    def predict(self, X):
        if self.steps is None:
            return X[:, 0] + 1
        return X[:, :1] + np.arange(1, self.steps + 1)


@pytest.fixture
def panel():
    """Both targets end at 9. Observations end at 19 for a and 9 for b."""
    series = pl.DataFrame({"s": ["b", "a"]})
    time = pl.DataFrame({"t": range(10), "y": range(10)})
    frame = series.join(time, how="cross").with_columns(w=pl.lit(1), obs=pl.int_range(pl.len()))
    return zk.Panel(
        frame.reverse(), keys="s", time="t", target="y", freq="1i", observed="obs", weight="w"
    )


@pytest.fixture
def events(panel):
    frame = panel.frame.with_columns(event=pl.col("t"))
    return panel.replace(frame=frame, known="event").as_of(5)


@pytest.fixture
def direct():
    return Direct(NextValue(), features=[LAG])


@pytest.fixture
def recursive():
    return Recursive(NextValue(), features=[LAG])


@pytest.mark.parametrize(
    "strategy,expected",
    [
        (Recursive, [10, 11, 12]),
        (Direct, [10, 10, 10]),
        (MultiOutput, [10, 11, 12]),
    ],
    ids=["recursive", "direct", "multi-output"],
)
def test_forecast_from_last_observation(panel, strategy, expected):
    model = strategy(NextValue(), features=[LAG])
    fitted = model.fit(panel, h=3)
    forecast = fitted.predict(panel.extend(3), h=3)

    assert forecast.select("s", "t").rows() == [(s, t) for s in ("a", "b") for t in (10, 11, 12)]
    assert forecast["pred"].to_list() == expected * 2


def test_recursive_rolling_mean_includes_predictions(panel, recursive):
    scaled = panel.replace(frame=panel.frame.with_columns(y=pl.col("y") * 0.1))
    # A user feature can share its name with the internal window index.
    rolling = LAG.rolling_mean(2).alias("_zk_slot")
    model = recursive.replace(features=[rolling], lookback=2)

    forecast = model.fit(scaled, h=3).predict(scaled.extend(3), h=3)

    assert forecast["pred"].to_list() == pytest.approx([1.85, 2.375, 3.1125] * 2)


def test_recursive_samples_propagate_residuals(panel, recursive):
    # The target rises by two. Each one-step forecast misses by one.
    double = panel.replace(frame=panel.frame.with_columns(y=2 * pl.col("t")))
    fitted = zk.Forecaster({"recursive": recursive}).fit(double, h=2)

    path = fitted.sample(1)

    assert path["pred"].to_list() == [20, 22] * 2


def test_recursive_lookback_on_expanding_folds(panel, recursive):
    ordered = panel.replace(frame=panel.frame.sort("s", "t").collect())
    forecaster = zk.Forecaster({"recursive": recursive.replace(lookback=2)})
    folds = zk.splits.expanding(h=2, folds=2)

    result = zk.backtest(forecaster, ordered, folds)

    assert result.select("t", "pred").rows() == [(6, 6), (7, 7), (8, 8), (9, 9)] * 2


def test_recursive_forecast_skips_missing_times(panel, recursive):
    future = panel.extend(3)
    sparse = future.replace(frame=future.frame.filter(pl.col("t") != 11))
    fitted = recursive.fit(panel, h=3)

    forecast = fitted.predict(sparse, h=3)

    assert forecast.select("t", "pred").rows() == [(10, 10), (12, 11)] * 2


def test_recursive_mean_across_series(panel, recursive):
    histories = panel.replace(frame=panel.frame.with_columns(y=pl.col("obs")))
    model = recursive.replace(features=[zk.across(LAG.mean().alias("mean"))])

    forecast = model.fit(histories, h=3).predict(histories.extend(3), h=3)

    assert forecast["pred"].to_list() == [15, 16, 17] * 2


def test_recursive_hold_outlasts_lookback(panel, recursive):
    model = recursive.replace(features=[zk.lag("obs", 1)], observed="hold", lookback=2)

    forecast = model.fit(panel, h=4).predict(panel.extend(4), h=4)

    assert forecast.select("s", "pred").rows() == [("a", 20)] * 4 + [("b", 10)] * 4


def test_pooled_estimator_keeps_per_series_origins(panel, recursive):
    frame = panel.frame.filter((pl.col("s") == "b") | (pl.col("t") < 7))
    staggered = panel.replace(frame=frame.with_columns(y=pl.col("obs")))
    fitted = recursive.replace(by="s", min_series=2).fit(staggered, h=3)

    forecast = fitted.predict(staggered.extend(3), h=3)

    assert len(fitted.models) == 1
    assert forecast.select("s", "t", "pred").rows() == [
        ("a", 7, 17),
        ("a", 8, 18),
        ("a", 9, 19),
        ("b", 10, 10),
        ("b", 11, 11),
        ("b", 12, 12),
    ]


def test_direct_mask_preserves_lag_and_weight_alignment(panel, direct):
    model = direct.replace(history=4, weight=pl.col("t"))
    forecaster = zk.Forecaster({"direct": model}, preprocessing=[zk.preprocessing.mask(7, 7)])

    train = forecaster.training_frame(panel, model="direct").collect()

    assert train.select("y_lag1", "y", "_zk_weight").rows() == [(5, 6, 6), (7, 8, 8), (8, 9, 9)] * 2


@pytest.mark.parametrize("step, lag", [(1, 2), (2, 2), (3, 3)])
def test_direct_training_uses_last_step_in_each_block(panel, direct, step, lag):
    model = direct.replace(block=2)

    train = model.training_frame(panel, step=step, h=3).collect()

    expected = [(t, t - lag) for t in range(lag, 10)]
    assert train.select("t", "y_lag1").rows() == expected * 2


@pytest.fixture
def offers(events):
    t = pl.col("t")
    frame = events.frame.with_columns(
        # A missing input on an unrelated step must not discard a training row.
        offer1=pl.when(t > 0).then(t + 10),
        offer2=pl.when((t <= 5) | (t == 7)).then(t + 20).otherwise(float("nan")),
    )
    return events.replace(frame=frame, known=["offer1", "offer2", "event"]).as_of(5)


@pytest.mark.parametrize(
    "options",
    [
        {"horizon_features": {1: ["offer1"], 2: ["offer2"]}},
        {"horizon_feature_templates": ["offer{h}"]},
    ],
)
def test_direct_selects_known_columns_by_step(offers, options, tmp_path):
    model = Direct(NextValue(), by="s", **options)
    rows = model.training_frame(offers, step=2, h=3).collect()
    assert rows.columns == ["s", "t", "offer2", "event", "y", "w", "_zk_weight"]
    assert len(rows) == 12
    fitted = zk.Forecaster({"direct": model}).fit(offers, h=3)
    forecast = fitted.predict()
    assert forecast["pred"].to_list() == [17, 28, 9] * 2
    assert_frame_equal(forecast, fitted.predict(data=offers))
    assert_frame_equal(forecast.filter(step=1), fitted.predict(h=1))
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)
    assert_frame_equal(forecast, restored.predict())
    assert_frame_equal(fitted.insample(), restored.insample())


def test_direct_sparse_horizon_features_with_quantiles(offers):
    model = Direct(
        histogram(),
        steps=[1, 3],
        features=[LAG],
        horizon_features={1: ["offer1"], 2: ["offer2"]},
        monotone={"offer1": 1},
    )
    fit = model.fit(offers, h=3, quantiles=[0.1, 0.9])
    assert fit.models[1, ()].encoder.names == ("offer1", "event", "y_lag1")
    assert fit.models[3, ()].encoder.names == ("event", "y_lag1")
    forecast = fit.predict(offers, h=3, quantiles=[0.1, 0.9])
    assert forecast["t"].to_list() == [6, 8, 6, 8]
    assert np.isfinite(forecast.select("pred", "q0.1", "q0.9").to_numpy()).all()


@pytest.mark.parametrize(
    "options,error",
    [
        ({"horizon_features": ["event"]}, "map steps"),
        ({"horizon_features": {0: ["event"]}}, "positive integers"),
        ({"horizon_features": {1: "event"}}, "column names"),
        ({"horizon_features": {1: ["event"]}, "horizon_feature_templates": ["a{h}"]}, "only one"),
        ({"horizon_feature_templates": ["sale_{h}_{h}"]}, "exactly one"),
        ({"horizon_feature_templates": ["a{h}"], "block": "all"}, "block=1"),
        ({"horizon_features": {1: ["obs"]}}, "known input"),
        ({"horizon_features": {1: ["event"]}, "exclude": ["event"]}, "known input"),
        ({"horizon_features": {4: ["event"]}}, "exceed h"),
        ({"horizon_features": {3: ["event"]}, "steps": [1, 2]}, "largest requested step"),
        ({"horizon_feature_templates": ["unmatched_{h}"]}, "No known columns"),
    ],
)
def test_invalid_horizon_features(events, direct, options, error):
    with pytest.raises(ValueError, match=error):
        direct.replace(**options).fit(events, h=3)


def test_templates_reject_conflicting_matches(events, direct):
    data = events.replace(frame=events.frame.with_columns(x12=pl.col("event")), known="x12")
    with pytest.raises(ValueError, match="Conflicting"):
        direct.replace(horizon_feature_templates=["x1{h}", "x{h}"]).fit(data, h=12)


def test_horizon_features_require_available_inputs(events):
    model = Direct(NextValue(), horizon_features={2: ["event"]})
    with pytest.raises(ValueError, match="no inputs for step 1"):
        model.fit(events, h=2)
    with pytest.raises(ValueError, match="lead shorter"):
        model.inputs(events.replace(lead={"event": 1}))


class LastPlusWidth:
    def fit(self, X, y, **kwargs):
        self.inputs = X
        self.labels = y
        self.coef_ = np.arange(1, X.shape[1] + 1)

    def predict(self, X):
        return X[:, -1] + X.shape[1]


def test_dirrec_trains_complete_windows_and_predicts_from_prior_steps(panel, tmp_path):
    model = DirRec(LastPlusWidth(), features=[LAG], by="s")
    trained = model.fit(panel, h=3)
    for step in (1, 2, 3):
        rows = model.training_frame(panel, step=step, h=3).collect().filter(s="a")
        previous = [f"_zk_target_{i}" for i in range(1, step)]
        estimator = trained.models[step, ("a",)].point
        assert rows["t"].to_list() == list(range(1, 8))
        assert rows["y"].to_list() == list(range(step, step + 7))
        np.testing.assert_array_equal(rows.select("y_lag1", *previous).to_numpy(), estimator.inputs)
        np.testing.assert_array_equal(rows["y"], estimator.labels)

    fc = zk.Forecaster({"chain": model})
    fitted = fc.fit(panel, h=3)
    assert fitted.predict()["pred"].to_list() == [10, 12, 15] * 2
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)
    assert restored.predict(h=2)["pred"].to_list() == [10, 12] * 2
    assert_frame_equal(restored.insample(), fitted.insample())
    assert_frame_equal(restored.importance(), fitted.importance())
    assert set(fitted.importance().filter(step=3)["feature"]) == {
        "y_lag1",
        "_zk_target_1",
        "_zk_target_2",
    }


def test_dirrec_anchors_known_columns_at_first_step_and_ignores_future_targets(events):
    model = DirRec(NextValue(), by="s", min_series=2)
    fit = model.fit(events, h=3)
    assert len(fit.models) == 3
    # Step one reads event=6. Later known values vary but the inputs stay at the origin.
    expected = fit.predict(events, h=3)
    assert expected["pred"].to_list() == [7, 7, 7] * 2
    changed = pl.when(pl.col("t") > 5).then(-100).otherwise("y")
    updated = events.replace(frame=events.frame.with_columns(changed.alias("y")).reverse())
    assert_frame_equal(model.fit(updated, h=3).predict(updated, h=3), expected)


def test_dirrec_excludes_windows_containing_masked_targets(panel):
    model = DirRec(NextValue(), features=[LAG])
    fc = zk.Forecaster({"chain": model}, preprocessing=[zk.preprocessing.mask(5, 5)])
    rows = fc.training_frame(panel, "chain", step=3).collect()
    expected = [
        (1, 0, 1, 2, 3),
        (2, 1, 2, 3, 4),
        (6, 5, 6, 7, 8),
        (7, 6, 7, 8, 9),
    ]
    assert rows.select("t", "y_lag1", "_zk_target_1", "_zk_target_2", "y").rows() == expected * 2


def test_dirrec_invalid_step_or_window(panel):
    model = DirRec(NextValue(), features=[LAG])
    with pytest.raises(ValueError, match="between 1 and h"):
        model.training_frame(panel, step=3, h=2)
    with pytest.raises(ValueError, match="No training rows"):
        model.fit(panel, h=10)
    collision = model.replace(features=[LAG.alias("_zk_target_1")])
    with pytest.raises(ValueError, match="conflict"):
        collision.fit(panel, h=2)


def test_multioutput_limits_known_values_to_requested_horizon(events):
    model = MultiOutput(NextValue(), features=[PEAK], exclude=["event"])
    fitted = model.fit(events, h=3)

    forecast = fitted.predict(events, h=2)

    assert forecast.select("t", "pred").rows() == [(6, 8), (7, 9)] * 2


def test_direct_updates_leave_original_known_values_intact(events, direct):
    model = direct.replace(features=[PEAK], exclude=["event"], steps=[1, 3])
    fitted = model.fit(events, h=3)
    changed = events.replace(frame=events.frame.with_columns(event=pl.col("event") + 10))

    updated = fitted.predict(changed, h=3)
    original = fitted.predict(events, h=3)

    assert updated.select("t", "pred").rows() == [(6, 19), (8, 19)] * 2
    assert original.select("t", "pred").rows() == [(6, 9), (8, 9)] * 2


def test_recursive_training_only_sees_known_history(events, recursive):
    model = recursive.replace(features=[PEAK])
    frame = model.training_frame(events, h=3).collect()

    assert frame["peak"].to_list() == [5] * 12


def test_multioutput_importance_by_horizon(panel, direct):
    class Coefficients(NextValue):
        def fit(self, X, y, **kwargs):
            super().fit(X, y, **kwargs)
            self.coef_ = np.arange(1, self.steps + 1)[:, None]

    model = MultiOutput(Coefficients(), features=[LAG])
    fitted = zk.Forecaster({"linear": model, "other": direct}).fit(panel, h=2)

    importance = fitted.importance()

    assert importance.select("model", "step", "importance").rows() == [
        ("linear", 1, 1.0),
        ("linear", 2, 2.0),
    ]


def test_unseen_category_is_reported_per_series(panel):
    frame = panel.frame.with_columns(region=pl.col("s").cast(pl.Categorical))
    train = panel.replace(frame=frame, static="region")
    fitted = zk.Forecaster({"direct": Direct(NextValue())}).fit(train, h=1)
    region = pl.col("s").replace({"a": "new"}).cast(pl.Categorical)
    updated = train.replace(frame=frame.with_columns(region=region))

    forecast = fitted.predict(data=updated)

    assert forecast["pred"].is_nan().to_list() == [True, False]
    assert fitted.report().select("s", "unseen").rows() == [("a", 1), ("b", 0)]


def test_all_null_categories_leave_no_one_hot_features(panel):
    frame = panel.frame.with_columns(brand=pl.lit(None, dtype=pl.String))
    train = panel.replace(frame=frame, static="brand")

    with pytest.raises(ValueError, match="no inputs"):
        Direct(NextValue(), dropna=False).fit(train, h=1)


@pytest.mark.parametrize(
    "options,error",
    [
        ({"steps": []}, "unique"),
        ({"steps": [1, 1]}, "unique"),
        ({"block": 0}, "positive"),
        ({"monotone": {"a": 1}}, "supported estimator"),
    ],
    ids=["empty-steps", "duplicate-steps", "block", "monotone"],
)
def test_invalid_direct_options(options, error):
    with pytest.raises(ValueError, match=error):
        Direct(NextValue(), **options)


@pytest.mark.parametrize("strategy", [Direct, DirRec, Recursive, MultiOutput])
def test_tabular_strategies_require_a_regressor(strategy):
    with pytest.raises(TypeError, match="fit and predict"):
        strategy(object())


@pytest.mark.parametrize(
    "options,error",
    [
        ({"features": []}, "no inputs"),
        ({"by": ["obs"]}, "key or static"),
        ({"exclude": ["missing"]}, "Unknown excluded"),
        ({"history": 0}, "one or more steps"),
        ({"steps": [3]}, "inside h"),
        ({"features": [zk.lag("y", 20)]}, "No training rows"),
    ],
    ids=["empty-features", "group", "exclude", "history", "horizon", "lag"],
)
def test_invalid_direct_training_plan(panel, direct, options, error):
    model = direct.replace(**options)

    with pytest.raises(ValueError, match=error):
        model.fit(panel, h=2)


def test_direct_training_step_must_be_positive(panel, direct):
    with pytest.raises(ValueError, match="step must"):
        direct.training_frame(panel, step=0)


def test_multioutput_rejects_quantile_training(panel):
    model = MultiOutput(NextValue(), features=[LAG])

    with pytest.raises(ValueError, match="Direct"):
        model.fit(panel, h=2, quantiles=[0.25])


@pytest.mark.parametrize(
    "h,quantiles,error",
    [(4, [], "exceeds"), (1, [], "No requested"), (2, [0.5], "not fitted")],
    ids=["long-horizon", "missing-step", "missing-quantile"],
)
def test_direct_rejects_untrained_forecasts(panel, direct, h, quantiles, error):
    fitted = direct.replace(steps=[2, 3]).fit(panel, h=3)

    with pytest.raises(ValueError, match=error):
        fitted.predict(panel.extend(h), h, quantiles)


@pytest.mark.parametrize("strategy", [Recursive, MultiOutput, DirRec])
def test_prediction_requires_fitted_groups(panel, strategy):
    fitted = strategy(NextValue(), features=[LAG], by="s").fit(panel, h=3)
    unseen = panel.replace(frame=panel.frame.with_columns(pl.col("s") + "_new"))

    with pytest.raises(ValueError, match="No fitted estimator"):
        fitted.predict(unseen.extend(3), h=3)


def test_recursive_lookback_must_cover_lag(panel, recursive):
    model = recursive.replace(features=[zk.lag("y", 3)], lookback=2)

    with pytest.raises(ValueError, match="lookback"):
        model.fit(panel, h=3)


def test_recursive_observed_lags_require_hold(panel, recursive):
    model = recursive.replace(features=[zk.lag("obs", 1)])

    with pytest.raises(ValueError, match="hold"):
        model.inputs(panel)


class Scalar(NextValue):
    def predict(self, X):
        return X[:, 0]


class Incomplete(NextValue):
    def predict(self, X):
        return np.zeros(len(X) - 1)


@pytest.mark.parametrize(
    "model,error",
    [
        (MultiOutput(Scalar(), features=[LAG]), "predict 3 values"),
        (DirRec(Incomplete(), features=[LAG]), "one prediction per series"),
        (
            Recursive(Incomplete(), features=[pl.col("t").alias("tick")]),
            "one prediction per series",
        ),
    ],
    ids=["scalar-multi-output", "incomplete-dirrec", "missing-series"],
)
def test_wrong_estimator_output_shape(panel, model, error):
    fitted = model.fit(panel, h=3)

    with pytest.raises(ValueError, match=error):
        fitted.predict(panel.extend(3), h=3)


def test_recursive_prediction_rejects_nonfinite_features(panel, recursive):
    score = pl.when(pl.col("t") > 9).then(float("inf")).otherwise(LAG)
    fitted = recursive.replace(features=[score.alias("score")]).fit(panel, h=3)

    with pytest.raises(ValueError, match="not finite"):
        fitted.predict(panel.extend(3), h=3)


def lightgbm():
    lgb = pytest.importorskip("lightgbm")
    return lgb.LGBMRegressor(n_estimators=5, n_jobs=1, min_child_samples=2, verbosity=-1)


def catboost():
    cat = pytest.importorskip("catboost")
    return cat.CatBoostRegressor(iterations=5, thread_count=1, depth=2)


def xgboost():
    xgb = pytest.importorskip("xgboost")
    return xgb.XGBRegressor(n_estimators=5, n_jobs=1, max_depth=2)


def histogram():
    ensemble = pytest.importorskip("sklearn.ensemble")
    return ensemble.HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=2)


@pytest.fixture(params=[lightgbm, catboost, xgboost, histogram])
def regressor(request):
    return request.param()


@pytest.mark.parametrize(
    "space, package, name, params",
    [
        (spaces.lightgbm, "lightgbm", "LGBMRegressor", dict(num_leaves=11, **BOOSTING)),
        (spaces.xgboost, "xgboost", "XGBRegressor", dict(max_depth=6, **BOOSTING)),
        (spaces.catboost, "catboost", "CatBoostRegressor", dict(depth=7, **BOOSTING)),
        (
            spaces.linear_regression,
            "sklearn.linear_model",
            "LinearRegression",
            dict(fit_intercept=False),
        ),
        (spaces.ridge, "sklearn.linear_model", "Ridge", dict(alpha=0.01)),
        (spaces.lasso, "sklearn.linear_model", "Lasso", dict(alpha=0.01)),
        (spaces.elastic_net, "sklearn.linear_model", "ElasticNet", dict(alpha=0.01, l1_ratio=0.4)),
        (
            spaces.random_forest,
            "sklearn.ensemble",
            "RandomForestRegressor",
            dict(n_estimators=63, min_samples_leaf=4, max_features=0.8),
        ),
    ],
    ids=["lightgbm", "xgboost", "catboost", "linear", "ridge", "lasso", "elastic-net", "forest"],
)
def test_search_space_configures_estimator(space, package, name, params):
    optuna = pytest.importorskip("optuna")
    estimator = getattr(pytest.importorskip(package), name)
    trial = optuna.trial.FixedTrial(params)

    model = space(trial)

    assert isinstance(model, estimator)
    assert trial.params == params
    assert params.items() <= model.get_params().items()


def test_quantile_regression_with_categorical_inputs(panel, regressor):
    frame = panel.frame.with_columns(category=pl.col("s"))
    categorical = panel.replace(frame=frame, static="category")
    model = Direct(regressor, features=[LAG], block="all", early_stopping=zk.splits.holdout(2))
    forecaster = zk.Forecaster({"gbm": model}, uncertainty=zk.uncertainty.quantile_regression())

    forecast = forecaster.forecast(categorical, h=2, quantiles=[0.1, 0.9])

    assert forecast.select("s", "t").rows() == [("a", 10), ("a", 11), ("b", 10), ("b", 11)]
    assert forecast["pred"].is_finite().all()
    assert (forecast["q0.1"] <= forecast["q0.9"]).all()


def test_decreasing_monotone_constraint(panel, regressor):
    model = Direct(regressor, features=[LAG], monotone={"y_lag1": -1})
    history = model.fit(panel, h=1).insample()

    for series in ("a", "b"):
        predictions = history.filter(s=series)["pred"]
        assert len(predictions) == 9
        assert predictions.is_sorted(descending=True)


def test_early_stopping_leaves_a_gap_before_validation(panel):
    ensemble = pytest.importorskip("sklearn.ensemble")

    class RecordRows(ensemble.HistGradientBoostingRegressor):
        def fit(self, X, y, **kwargs):
            self.training = set(y)
            self.validation = set(kwargs["y_val"])

    split = zk.splits.holdout(2, gap=2)
    model = Direct(RecordRows(), features=[LAG], early_stopping=split, refit_full=False)
    estimator = model.fit(panel, h=1).models[1, ()].point

    assert estimator.training == {1, 2, 3, 4, 5}
    assert estimator.validation == {8, 9}


def test_dirrec_holdout_reserves_the_complete_target_window(panel):
    ensemble = pytest.importorskip("sklearn.ensemble")

    class RecordRows(ensemble.HistGradientBoostingRegressor):
        def fit(self, X, y, **kwargs):
            self.training = set(y)
            self.validation = set(kwargs["y_val"])

    split = zk.splits.holdout(3, gap=1)
    model = DirRec(RecordRows(), features=[LAG], early_stopping=split, refit_full=False)
    fitted = model.fit(panel, h=3)
    # Training windows end by t=5. The single validation window covers t=7..9.
    for step in (1, 2, 3):
        estimator = fitted.models[step, ()].point
        assert estimator.training == {step, step + 1, step + 2}
        assert estimator.validation == {step + 6}


@pytest.fixture
def ridge():
    return pytest.importorskip("sklearn.linear_model").Ridge()


@pytest.mark.parametrize(
    "options,error",
    [
        ({"monotone": {"x": 1}}, "monotonic_cst"),
        ({"early_stopping": zk.splits.holdout(3)}, "validation set"),
    ],
    ids=["monotone", "early-stopping"],
)
def test_ridge_unsupported_options(ridge, options, error):
    with pytest.raises(ValueError, match=error):
        Direct(ridge, **options)


def test_ridge_rejects_quantile_regression(panel, ridge):
    model = Direct(ridge, features=[LAG])

    with pytest.raises(ValueError, match="quantile objective"):
        model.fit(panel, h=1, quantiles=[0.5])


@pytest.mark.parametrize(
    "options,error",
    [
        ({"monotone": {"x": 2}}, "monotone values"),
        ({"monotone": {"x": 1}}, "columns received"),
        ({"early_stopping": zk.splits.holdout(30)}, "shorten the holdout"),
    ],
    ids=["direction", "column", "holdout"],
)
def test_invalid_boosting_options(panel, options, error):
    model = Direct(histogram(), features=[LAG])

    with pytest.raises(ValueError, match=error):
        model.replace(**options).fit(panel, h=2)


def test_catboost_without_sklearn(panel, monkeypatch):
    model = Direct(catboost(), features=[LAG])
    monkeypatch.setitem(sys.modules, "sklearn.base", None)

    forecast = model.fit(panel, h=1).predict(panel.extend(1), h=1)

    assert forecast["pred"].is_finite().to_list() == [True, True]


def test_lightgbm_honors_predict_override(panel):
    lgb = pytest.importorskip("lightgbm")

    class Constant(lgb.LGBMRegressor):
        def predict(self, X):
            return np.full(len(X), 42.0)

    estimator = Constant(n_jobs=1, n_estimators=2, verbosity=-1)
    model = Recursive(estimator, features=[LAG])
    forecast = model.fit(panel, h=1).predict(panel.extend(1), h=1)

    assert forecast["pred"].to_list() == [42, 42]


@pytest.fixture
def recursive_lgbm():
    return Recursive(lightgbm(), features=zk.lags("y", 1, 2))


def test_native_lightgbm_matches_sklearn_trees(panel, recursive_lgbm):
    unweighted = panel.replace(weight=None)
    # Gain importance selects the sklearn wrapper for the same training data.
    wrapper = recursive_lgbm.replace(estimator=lightgbm().set_params(importance_type="gain"))
    expected = wrapper.fit(unweighted, h=3).models[1, ()].point.booster_
    actual = recursive_lgbm.fit(unweighted, h=3).models[1, ()].point.booster_

    assert actual.params == expected.params
    assert actual.model_to_string() == expected.model_to_string()


def test_recursive_lightgbm_roundtrip(panel, recursive_lgbm, tmp_path):
    forecaster = zk.Forecaster({"gbm": recursive_lgbm})
    fitted = forecaster.fit(panel.replace(weight=None), h=3)
    fitted.save(tmp_path)
    restored = zk.load(tmp_path)

    assert_frame_equal(restored.predict(), fitted.predict(), check_exact=True)
    assert_frame_equal(restored.importance(), fitted.importance(), check_exact=True)
