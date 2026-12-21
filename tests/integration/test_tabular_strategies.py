"""Estimator contracts on panels with overlapping histories."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models.tabular import Direct, MultiOutput, Recursive


class Previous:
    """Predict the first lag and record the training matrices."""

    def fit(self, X, y, **kwargs):
        self.X, self.y, self.kwargs = X, y, kwargs

    def predict(self, X):
        if self.y.ndim == 2:
            return X[:, :1] + np.arange(1, self.y.shape[1] + 1)
        return X[:, 0] + 1


def panel():
    return zk.Panel(
        pl.DataFrame(
            {
                "s": ["b"] * 10 + ["a"] * 10,
                "t": list(range(10)) * 2,
                "y": list(range(10)) * 2,
                "w": [1] * 20,
                "obs": list(range(20)),
            }
        ).reverse(),
        keys=["s"],
        time="t",
        target="y",
        freq="1i",
        observed=["obs"],
        weight="w",
    )


@pytest.mark.parametrize(
    "kind,kwargs,expected",
    [
        (Direct, {}, [10, 10, 10]),
        (Direct, {"block": 2}, [9, 10, 10]),
        (Direct, {"block": "all"}, [8, 9, 10]),
        (Direct, {"steps": [1, 3]}, [10, 10]),
        (Recursive, {"lookback": 2}, [10, 11, 12]),
        (MultiOutput, {}, [10, 11, 12]),
    ],
)
def test_strategies(kind, kwargs, expected):
    estimator = Previous()
    model = kind(estimator, features=[zk.lag("y", 1)], **kwargs)
    fitted = zk.Forecaster({"a": model}).fit(panel(), h=3)
    assert fitted.predict()["pred"].to_list() == expected * 2
    assert not hasattr(estimator, "X")


@pytest.mark.parametrize("kind", [Direct, Recursive, MultiOutput])
def test_fitting_another_horizon_preserves_the_original_fit(kind):
    p = panel()
    spec = kind(Previous(), features=[zk.lag("y", 1)])
    original = spec.fit(p, 3)
    forecast = original.predict(p.extend(3), 3)
    short = spec.fit(p, 1)
    assert short.models[1, ()].point is not original.models[1, ()].point
    assert original.predict(p.extend(3), 3).equals(forecast)
    assert short.predict(p.extend(1), 1)["pred"].to_list() == [10, 10]


@pytest.mark.parametrize("h", [1, 3])
def test_multioutput_reports_coefficients_for_each_horizon(h):
    class Coefficients(Previous):
        def fit(self, X, y, **kwargs):
            super().fit(X, y, **kwargs)
            assert y.ndim == 2
            self.coef_ = np.arange(1, y.shape[1] + 1)[:, None]

    fitted = MultiOutput(Coefficients(), features=[zk.lag("y", 1)]).fit(panel(), h)
    assert fitted.importance().rows() == [(s, "y_lag1", float(s)) for s in range(1, h + 1)]


def test_recursive_checks_and_feedback():
    p = panel()
    m = Recursive(Previous(), features=[zk.lag("obs", 1)])
    with pytest.raises(ValueError, match="hold"):
        m.inputs(p)
    pred = m.replace(observed="hold").fit(p, 3).predict(p.extend(3), 3)
    assert pred.sort("s", "t")["pred"].to_list() == [20] * 3 + [10] * 3
    with pytest.raises(ValueError, match="lookback"):
        m.replace(features=[zk.lag("y", 3)], lookback=2).fit(p, 3)
    state = m.replace(features=[zk.lag("y", 1)]).fit(p, 3)
    errors = pl.DataFrame({"s": ["a", "b"], "t": [10, 10], "error": [1, -1]})
    assert state.predict(p.extend(3), 3, errors=errors).sort("s", "t")["pred"].to_list() == [
        11,
        12,
        13,
        9,
        10,
        11,
    ]


def test_recursive_lag_updates_match_rebuilding_the_whole_history():
    class Combine(Previous):
        def predict(self, X):
            return X @ np.asarray([0.3, 0.4, 0.3])

    p = panel()
    p = p.replace(
        frame=p.frame.filter((pl.col("s") == "a") | (pl.col("t") > 1)).with_columns(
            (pl.col("y") + (pl.col("s") == "a") * 7).alias("y")
        )
    )
    features = [
        zk.lag("y", 1),
        zk.lag("y", 3).rolling_mean(2).alias("rolling"),
        (pl.col("rolling") + zk.lag("y", 2).mean()).alias("combined"),
    ]
    model = Recursive(Combine(), features=features, by="s")
    # Reading an observed lag requires rebuilding the step-dependent clamp.
    # Excluding it from the regressor leaves its predictions unchanged.
    rebuilt = model.replace(
        features=[*features, zk.lag("obs", 1)], observed="hold", exclude=["obs_lag1"]
    )
    original = model.fit(p, 7)
    forecast = original.predict(p.extend(7), 7)
    reference = rebuilt.fit(p, 7).predict(p.extend(7), 7)
    assert forecast.equals(reference)
    assert original.predict(p.extend(7), 7).equals(reference)


def test_recursive_scopes_and_noncontiguous_steps_use_complete_grid():
    from zukunft.features import RecursiveFeatures

    p = panel()
    source = p.extend(3)
    model = Recursive(Previous(), features=[zk.across(zk.lag("y", 1).mean().alias("mean"))])
    assert model.fit(p, 3).predict(source, 3)["pred"].to_list() == [10, 11, 12] * 2
    broken = source.indexed().filter(pl.col("__step") != 2).collect()
    assert RecursiveFeatures.prepare(p, broken, [zk.lag("y", 1)], 3) is None


def test_values_weights_and_types():
    p = panel()
    m = Direct(Previous(), features=[zk.lag("y", 1)], weight=pl.lit(2), history=5, by=["s"])
    fitted = m.fit(p, 1)
    assert len(fitted.models) == 2
    for fitted_estimator in fitted.models.values():
        np.testing.assert_array_equal(fitted_estimator.point.X[:, 0], np.arange(4, 9))
        np.testing.assert_array_equal(fitted_estimator.point.kwargs["sample_weight"], [2] * 5)
        assert fitted_estimator.point.X.dtype == np.float32


def make_estimator(backend):
    package = pytest.importorskip(backend)
    if backend == "lightgbm":
        return package.LGBMRegressor(n_estimators=5, n_jobs=1, min_child_samples=2, verbosity=-1)
    if backend == "catboost":
        return package.CatBoostRegressor(iterations=5, thread_count=1, verbose=False, depth=2)
    if backend == "xgboost":
        return package.XGBRegressor(n_estimators=5, n_jobs=1, max_depth=2)
    return package.HistGradientBoostingRegressor(max_iter=5, min_samples_leaf=2)


@pytest.mark.parametrize("backend", ["lightgbm", "catboost", "xgboost", "sklearn.ensemble"])
def test_adapter(backend):
    est = make_estimator(backend)
    p = panel()
    p = p.replace(frame=p.frame.with_columns(pl.col("s").alias("category")), static=["category"])
    m = Direct(est, features=[zk.lag("y", 1)], block="all", early_stopping=zk.splits.holdout(h=2))
    fc = zk.Forecaster({"g": m}, uncertainty=zk.uncertainty.quantile_regression())
    fitted = fc.fit(p, 2, quantiles=[0.1, 0.9])
    assert fitted.report().height == 2
    pred = fitted.predict()
    assert pred["pred"].is_finite().all()
    assert (pred["q0.1"] <= pred["q0.9"]).all()
    if backend != "sklearn.ensemble":
        assert fitted.importance().height == 4
    constrained = m.replace(monotone={"y_lag1": 1}, early_stopping=None)
    result = constrained.fit(p, 2).predict(p.extend(2), 2)
    assert result.height == 4


def test_one_hot_and_unknown_categories():
    p = panel()
    p = p.replace(
        frame=p.frame.with_columns(pl.col("s").alias("region").cast(pl.Categorical)),
        static=["region"],
    )
    m = Direct(Previous())
    state = m.fit(p, 1)
    assert state.models[1, ()].point.X.shape == (20, 2)
    unseen = p.replace(
        frame=p.frame.with_columns(pl.lit("new").alias("region").cast(pl.Categorical))
    )
    result = state.predict(unseen.extend(1), 1)
    assert result["pred"].is_nan().all()
    assert state.unseen["unseen"].to_list() == [1, 1]


def test_lightgbm_native_prediction_matches_sklearn_and_preserves_overrides():
    from zukunft.models.tabular.estimators import adapter

    lgb = pytest.importorskip("lightgbm")
    p = panel()
    model = Recursive(
        make_estimator("lightgbm"),
        features=zk.lags("y", 1, 2),
        early_stopping=zk.splits.holdout(h=2),
        refit_full=False,
    )
    trained = model.fit(p, 3).models[1, ()]
    X, _ = trained.encoder.encode(model.training_frame(p).collect())
    assert X.flags.c_contiguous
    direct = Direct(make_estimator("lightgbm"), features=zk.lags("y", 1, 2))
    learned = direct.fit(p, 1).models[1, ()]
    matrix, _ = learned.encoder.encode(direct.training_frame(p).collect())
    assert matrix.flags.f_contiguous
    np.testing.assert_array_equal(matrix, X)
    expected = trained.point.predict(X)
    np.testing.assert_array_equal(adapter(trained.point).predict(X), expected)

    class Offset(lgb.LGBMRegressor):
        def predict(self, X):
            return super().predict(X) + 10

    override = Offset(n_jobs=1, n_estimators=5, min_child_samples=2, verbosity=-1)
    override.fit(X, np.arange(len(X)))
    np.testing.assert_array_equal(adapter(override).predict(X), override.predict(X))


def test_multi_output_calls_estimator_once():
    class Counting(Previous):
        calls = 0

        def predict(self, X):
            self.calls += 1
            return super().predict(X)

    p = panel()
    m = MultiOutput(Counting(), features=[zk.lag("y", 1)])
    state = m.fit(p, 3)
    regressor = state.models[1, ()].point
    initial = regressor.calls
    state.predict(p.extend(3), 3)
    assert regressor.calls - initial == 1


@pytest.mark.parametrize("kind", [Recursive, Direct, MultiOutput])
def test_insample_is_on_demand_and_cached(kind):
    class Counting(Previous):
        sizes = ()

        def predict(self, X):
            self.sizes += (len(X),)
            return super().predict(X)

    p = panel()
    state = kind(Counting(), features=[zk.lag("y", 1)], by=["s"]).fit(p, 3)
    estimator = state.models[1, ("a",)].point
    assert estimator.sizes == ()
    state.predict(p.extend(3), 3)
    assert set(estimator.sizes) == {1}
    expected = 7 if kind is MultiOutput else 9
    first = state.insample()
    assert first.height == 2 * expected
    assert first["pred"].to_list() == list(range(1, expected + 1)) * 2
    first.drop_in_place("pred")
    assert "pred" in state.insample()
    assert estimator.sizes.count(expected) == 1


def test_observed_hold_retains_cutoff_past_lookback():
    p = panel()
    m = Recursive(Previous(), features=[zk.lag("obs", 1)], observed="hold", lookback=2)
    result = m.fit(p, 4).predict(p.extend(4), 4)
    assert result["pred"].to_list() == [20] * 4 + [10] * 4


def test_holdout_gap_and_refit(monkeypatch):
    regressor = make_estimator("sklearn.ensemble")
    fit = type(regressor).fit
    seen = []

    def capture(estimator, X, y, **kwargs):
        seen.append((sorted(set(y)), sorted(set(kwargs.get("y_val", [])))))
        return fit(estimator, X, y, **kwargs)

    monkeypatch.setattr(type(regressor), "fit", capture)
    spec = Direct(regressor, features=[zk.lag("y", 1)], early_stopping=zk.splits.holdout(2, gap=2))
    spec.fit(panel(), 1)
    assert seen == [([1, 2, 3, 4, 5], [8, 9]), (list(range(1, 10)), [])]


@pytest.mark.parametrize("kind, rows", [(Recursive, 15), (MultiOutput, 11)])
def test_grouped_feedback_with_staggered_origins(kind, rows):
    p = panel()
    p = p.replace(
        frame=p.frame.filter((pl.col("s") == "b") | (pl.col("t") < 7)).with_columns(
            (pl.col("y") + (pl.col("s") == "b").cast(pl.Int64) * 100).alias("y")
        )
    )
    spec = kind(Previous(), features=[zk.lag("y", 1)], by=["s"], min_series=2)
    state = spec.fit(p, 3)
    assert len(state.models) == 1
    assert state.insample().height == rows
    extended = p.extend(3)
    before = extended.frame.collect()
    first = state.predict(extended, 3)
    assert first["pred"].to_list() == [7, 8, 9, 110, 111, 112]
    assert first.equals(state.predict(extended, 3))
    assert before.equals(extended.frame.collect())
    with pytest.raises(ValueError, match="No fitted estimator"):
        state.predict(extended.replace(frame=extended.frame.with_columns(pl.col("s") + "_new")), 3)


def test_lookback_ignores_floating_window_roundoff():
    p = panel()
    p = p.replace(frame=p.frame.with_columns(pl.Series("y", np.random.default_rng(1).random(20))))
    features = [zk.lag("y", 1).rolling_mean(7).alias("mean")]
    model = Recursive(Previous(), features=features, lookback=7)
    assert model.fit(p, 1).predict(p.extend(1), 1)["pred"].is_finite().all()
    with pytest.raises(ValueError, match="lookback"):
        model.replace(lookback=6).fit(p, 1)


def test_lag_alignment_and_censored_training_labels():
    p = panel()
    spec = Direct(Previous(), features=[zk.lag("y", 1)], block=3)
    frame = spec.training_frame(p, step=1, h=3).collect()
    assert frame["y_lag1"].to_list() == list(range(7)) * 2
    assert frame["y"].to_list() == list(range(3, 10)) * 2
    fc = zk.Forecaster({"a": spec}, preprocessing=[zk.preprocessing.mask(3, 4)])
    train = fc.training_frame(p, model="a").collect()
    assert not train["t"].is_between(3, 4).any()
    assert train["y"].to_list() == train["t"].to_list()


def test_direct_shared_index_preserves_per_horizon_scales_and_weights():
    p = panel().as_of(9)
    masked = zk.preprocessing.preprocess([zk.preprocessing.mask(5, 5)], p)
    scaled, _ = zk.transforms.fit_transforms([zk.transforms.scale("mean_abs", window=2)], masked)
    model = Direct(Previous(), features=[zk.lag("y", 1), zk.lag("obs", 2)])
    fitted = model.fit(scaled, 3)
    for step in (1, 2, 3):
        expected = model.training_frame(scaled, step, h=3).collect()
        estimator = fitted.models[step, ()].point
        np.testing.assert_array_equal(
            estimator.X, expected.select("y_lag1", "obs_lag2").to_numpy().astype(np.float32)
        )
        np.testing.assert_array_equal(estimator.y, expected["y"])
        np.testing.assert_array_equal(estimator.kwargs["sample_weight"], expected["_zk_weight"])


@pytest.mark.parametrize(
    "kind,kwargs,error",
    [
        (Direct, {"steps": []}, "unique"),
        (Direct, {"block": 0}, "positive"),
        (Direct, {"min_series": 0}, "min_series"),
        (Direct, {"monotone": {"a": 1}}, "supported estimator"),
        (Recursive, {"observed": "future"}, "hold"),
    ],
)
def test_configuration_errors(kind, kwargs, error):
    with pytest.raises(ValueError, match=error):
        kind(Previous(), **kwargs)


def test_invalid_training_plans():
    p = panel()
    m = Direct(Previous(), features=[zk.lag("y", 1)])
    with pytest.raises(TypeError, match="fit and predict"):
        Direct(object())
    with pytest.raises(ValueError, match="no inputs"):
        Direct(Previous()).inputs(p)
    with pytest.raises(ValueError, match="key or static"):
        m.replace(by=["obs"]).inputs(p)
    with pytest.raises(ValueError, match="Unknown excluded"):
        m.replace(exclude=["missing"]).inputs(p)
    with pytest.raises(ValueError, match="one or more steps"):
        m.replace(history=0).fit(p, 2)
    with pytest.raises(ValueError, match="step must"):
        m.training_frame(p, step=0)
    with pytest.raises(ValueError, match="inside h"):
        m.replace(steps=[3]).fit(p, 2)
    with pytest.raises(ValueError, match="not finite"):
        m.replace(features=[pl.lit(float("inf")).alias("bad")]).fit(p, 2)
    with pytest.raises(ValueError, match="No training rows"):
        m.replace(features=[zk.lag("y", 20)]).fit(p, 2)
    with pytest.raises(ValueError, match="quantile objective"):
        m.fit(p, 2, [0.25])
    with pytest.raises(ValueError, match="Direct"):
        MultiOutput(Previous(), features=m.features).fit(p, 2, [0.25])


def test_fitted_horizon_and_quantile_validation():
    p = panel()
    m = Direct(Previous(), features=[zk.lag("y", 1)], steps=[2, 3])
    f = m.fit(p, 3)
    assert f.importance().is_empty()
    assert f.predict(p.extend(2), 2).height == 2
    with pytest.raises(ValueError, match="exceeds"):
        f.predict(p.extend(4), 4)
    with pytest.raises(ValueError, match="No requested"):
        f.predict(p.extend(1), 1)
    with pytest.raises(ValueError, match="not fitted"):
        f.predict(p.extend(2), 2, [0.5])


def test_sklearn_capability_checks():
    linear = pytest.importorskip("sklearn.linear_model")
    gradient = pytest.importorskip("sklearn.ensemble").GradientBoostingRegressor(n_estimators=3)
    with pytest.raises(ValueError, match="monotonic_cst"):
        Direct(linear.Ridge(), monotone={"x": 1})
    with pytest.raises(ValueError, match="validation set"):
        Direct(linear.Ridge(), early_stopping=zk.splits.holdout(3))
    with pytest.raises(ValueError, match="quantile objective"):
        Direct(linear.Ridge(), features=[zk.lag("y", 1)]).fit(panel(), 1, [0.5])
    with pytest.raises(ValueError, match="monotone values"):
        Direct(make_estimator("sklearn.ensemble"), monotone={"x": 2})
    hist = Direct(make_estimator("sklearn.ensemble"), features=[zk.lag("y", 1)])
    with pytest.raises(ValueError, match="columns received"):
        hist.replace(monotone={"x": 1}).inputs(panel())
    with pytest.raises(ValueError, match="shorten the holdout"):
        hist.replace(early_stopping=zk.splits.holdout(30)).fit(panel(), 2)
    p = panel()
    state = Direct(gradient, features=[zk.lag("y", 1)]).fit(p, 1, [0.25])
    assert state.predict(p.extend(1), 1, [0.25])["q0.25"].is_finite().all()


def test_multioutput_requires_vector_predictions():
    class Scalar(Previous):
        def predict(self, X):
            return X[:, 0]

    p = panel()
    f = MultiOutput(Scalar(), features=[zk.lag("y", 1)]).fit(p, 3)
    with pytest.raises(ValueError, match="predict 3 values"):
        f.predict(p.extend(3), 3)


def test_empty_one_hot_encoding():
    p = panel()
    p = p.replace(
        frame=p.frame.with_columns(pl.lit(None, dtype=pl.String).alias("brand")), static=["brand"]
    )
    with pytest.raises(ValueError, match="no inputs"):
        Direct(Previous(), dropna=False).fit(p, 1)


def test_catboost_without_sklearn(monkeypatch):
    import sys

    catboost = pytest.importorskip("catboost")
    estimator = catboost.CatBoostRegressor(iterations=2, thread_count=1)
    model = Direct(estimator, features=[zk.lag("y", 1)])
    with monkeypatch.context() as env:
        env.setitem(sys.modules, "sklearn.base", None)
        state = model.fit(panel(), 1)
    assert estimator.get_params().get("verbose") is None
    assert state.models[1, ()].point.get_params()["verbose"] is False
    assert state.predict(panel().extend(1), 1)["pred"].is_finite().all()


@pytest.mark.parametrize("kind", [Direct, Recursive])
def test_same_panel_prediction_reuses_only_requested_rows(kind, tmp_path):
    p = panel()
    p = p.replace(frame=p.frame.with_columns(event=pl.col("t")), known="event").as_of(5)
    options = {"lookback": 5} if kind is Recursive else {}
    spec = kind(
        Previous(),
        features=[pl.col("event").max().alias("peak"), zk.lag("y", 1)],
        exclude=["event"],
        **options,
    )
    fit = zk.Forecaster({"model": spec}).fit(p, 3)
    current = fit.predict()
    # Row 9 lies beyond this horizon and cannot change the reduction.
    assert current["pred"].to_list() == [9] * 6
    assert fit.predict(2)["pred"].to_list() == [8] * 4
    changed = p.replace(
        frame=p.frame.with_columns(
            event=pl.when(pl.col("t") == 8).then(44).otherwise(pl.col("event"))
        )
    )
    assert fit.predict(data=changed)["pred"].to_list() == [45] * 6
    assert fit.predict().equals(current)
    history = fit.insample()
    fit.save(tmp_path)
    restored = zk.load(tmp_path)
    assert restored.predict().equals(current)
    assert restored.insample().equals(history)
    assert restored.predict(data=changed)["pred"].to_list() == [45] * 6


def test_bounded_recursive_keeps_feature_names_independent_of_internal_slots():
    p = panel()
    p = p.replace(frame=p.frame.with_columns(s=(pl.col("s") == "a").cast(pl.Int64)))
    model = Recursive(Previous(), features=[(pl.col("s") + pl.col("t")).alias("_zk_slot")])
    grid = p.extend(3)
    bounded = model.replace(lookback=2).fit(p, 3).predict(grid, 3)
    expected = model.fit(p, 3).predict(grid, 3)
    assert bounded.equals(expected)
    assert bounded["pred"].to_list() == [11, 12, 13, 12, 13, 14]


def test_recursive_training_uses_only_history_with_or_without_lookback():
    p = panel()
    p = p.replace(
        frame=p.frame.with_columns(event=pl.col("t"), region=pl.lit(1)).filter(
            (pl.col("s") == "a") | (pl.col("t") > 1)
        ),
        keys=["region", "s"],
        known="event",
    ).as_of(5)
    m = Recursive(Previous(), features=[pl.col("event").max().alias("peak")])
    expected = m.training_frame(p, h=3).collect()
    assert expected["peak"].to_list() == [5] * 10
    for spec in (m, m.replace(lookback=5)):
        fit = spec.fit(p, 3)
        np.testing.assert_array_equal(
            fit.models[1, ()].point.X,
            expected.select("event", "peak").to_numpy(),
        )


def test_multioutput_limits_future_covariate_reductions_to_requested_horizon():
    p = panel()
    p = p.replace(frame=p.frame.with_columns(event=pl.col("t")), known="event").as_of(5)
    spec = MultiOutput(
        Previous(), features=[pl.col("event").max().alias("peak")], exclude=["event"]
    )
    fit = spec.fit(p, 3)
    assert fit.predict(p, 3)["pred"].to_list() == [9, 10, 11] * 2
    assert fit.predict(p, 2)["pred"].to_list() == [8, 9] * 2


def test_estimator_checks_nullable_numeric_inputs_without_discarding_nulls():
    p = panel()
    m = Recursive(Previous(), dropna=False, features=[zk.lag("y", 1).cast(pl.Float64).alias("lag")])
    matrix = m.fit(p, 2).models[1, ()].point.X
    assert np.isnan(matrix[:, 0]).sum() == 2
    corrupt = p.replace(
        frame=p.frame.with_columns(
            y=pl.when(pl.col("t") == 3).then(float("inf")).otherwise(pl.col("y"))
        )
    )
    with pytest.raises(ValueError, match="not finite"):
        m.fit(corrupt, 2)


def test_recursive_prediction_rejects_an_incomplete_numeric_vector():
    class Incomplete(Previous):
        def predict(self, X):
            return np.zeros(len(X) - 1)

    p = panel()
    m = Recursive(Incomplete(), features=[zk.lag("y", 1)])
    with pytest.raises(ValueError, match="one prediction per series"):
        m.fit(p, 3).predict(p.extend(3), 3)


def test_recursive_numeric_projection_rejects_nonfinite_prediction_features():
    p = panel()
    score = pl.when(pl.col("t") > 9).then(float("inf")).otherwise(zk.lag("y", 1))
    m = Recursive(Previous(), features=[score.alias("score")])
    with pytest.raises(ValueError, match="not finite"):
        m.fit(p, 3).predict(p.extend(3), 3)


def test_recursive_schema_validation_tracks_roles_and_spec_replacement():
    p = panel().replace(known=["obs"], observed=())
    m = Recursive(Previous(), features=[(pl.col("obs") + 1).alias("score")])
    assert m.inputs(p) == m.inputs(p.as_of(4)) == ("obs", "score")
    with pytest.raises(ValueError, match="cannot read"):
        m.inputs(panel())
    with pytest.raises(ValueError, match="cannot read"):
        m.replace(features=[pl.col("y").alias("future")]).inputs(p)


def test_lightgbm_plain_numeric_fit_preserves_estimator_and_persistence(tmp_path):
    from zukunft.models.tabular.lightgbm import LightGBMPoint

    lgb = pytest.importorskip("lightgbm")
    t = np.tile(np.arange(90), 3)
    y = np.sin(t * 0.3) + np.arange(len(t)) * 0.01
    p = zk.Panel(
        pl.DataFrame({"s": np.repeat([3, 5, 6], 90), "t": t, "y": y, "event": t % 7}),
        keys="s",
        time="t",
        target="y",
        known="event",
        freq="1i",
    )
    grid = p.as_of(80)
    params = dict(n_estimators=20, min_child_samples=4, random_state=12, n_jobs=1, verbosity=-1)
    estimator = lgb.LGBMRegressor(**params)
    original = estimator.get_params()
    model = Recursive(
        estimator,
        features=[zk.lags("y", 1, 2), zk.lag("y", 1).rolling_mean(4).alias("mean")],
        lookback=4,
    )
    # A callback list selects the regular sklearn fit with the same model.
    regular = model.replace(fit_kwargs={"callbacks": []})
    native = model.fit(grid, 4).models[1, ()].point
    reference = regular.fit(grid, 4).models[1, ()].point
    assert isinstance(native, LightGBMPoint)
    assert isinstance(reference, lgb.LGBMRegressor)
    assert native.booster_.params == reference.booster_.params
    assert native.booster_.model_to_string() == reference.booster_.model_to_string()
    np.testing.assert_array_equal(native.feature_importances_, reference.feature_importances_)
    fc = zk.Forecaster({"g": model})
    expected = zk.Forecaster({"g": regular})
    fast, slow = fc.fit(grid, 4), expected.fit(grid, 4)
    assert fast.predict().equals(slow.predict())
    assert fast.insample().equals(slow.insample())
    assert fast.importance().equals(slow.importance())
    assert fast.report().equals(slow.report())
    updated = p.as_of(85)
    assert fast.predict(data=updated).equals(slow.predict(data=updated))
    fast.save(tmp_path)
    restored = zk.load(tmp_path)
    assert restored.predict().equals(slow.predict())
    assert restored.predict(data=updated).equals(slow.predict(data=updated))
    assert restored.importance().equals(slow.importance())
    cv = zk.splits.expanding(4, 3)
    assert zk.backtest(fc, p, cv).equals(zk.backtest(expected, p, cv))
    assert estimator.get_params() == original and not hasattr(estimator, "fitted_")


def test_lightgbm_gain_and_custom_training_keep_sklearn_path():
    lgb = pytest.importorskip("lightgbm")
    p = panel().replace(weight=None)
    params = dict(n_estimators=3, n_jobs=1, min_child_samples=2, verbosity=-1)
    estimator = lgb.LGBMRegressor(**params, importance_type="gain")
    model = Recursive(estimator, features=[zk.lag("y", 1)])
    point = model.fit(p, 3).models[1, ()].point
    assert isinstance(point, lgb.LGBMRegressor)
    events = []

    def record(event):
        events.append(event.iteration)

    learner = model.replace(
        estimator=lgb.LGBMRegressor(**params), fit_kwargs={"callbacks": [record]}
    )
    active = learner.fit(p, 3).models[1, ()].point
    assert isinstance(active, lgb.LGBMRegressor)
    assert events == [0, 1, 2]
