"""Model payloads, portable input snapshots and version checks."""

import json

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


def test_nested_snapshot(tmp_path):
    p = zk.datasets.synthetic(n_series=2, length=30, h=2).train
    source = tmp_path / "source.parquet"
    p.frame.sink_parquet(source)
    model = zk.models.Residual(zk.models.Naive(), zk.models.Naive())
    f = zk.Forecaster({"both": model}).fit(p.replace(frame=pl.scan_parquet(source)), 2)
    result = f.predict()
    target = tmp_path / "saved"
    f.save(target)
    source.unlink()
    loaded = zk.load(target)
    assert_frame_equal(result, loaded.predict())
    assert_frame_equal(result, loaded.predict(data=p))
    loaded.save(target)
    assert_frame_equal(result, zk.load(target).predict())


def test_incompatible_versions(tmp_path):
    f = zk.Forecaster({"last": zk.models.Naive()}).fit(zk.datasets.air_passengers().train, 2)
    f.save(tmp_path)
    versions = tmp_path / "versions.json"
    old = json.loads(versions.read_text())
    versions.write_text(json.dumps({**old, "polars": "1.0"}))
    with pytest.raises(ValueError, match="polars==1.0"):
        zk.load(tmp_path)
    versions.write_text(json.dumps({**old, "format": "future"}))
    with pytest.raises(ValueError, match="Unknown saved model format"):
        zk.load(tmp_path)
    del old["format"]
    versions.write_text(json.dumps(old))
    with pytest.raises(ValueError, match="Unknown saved model format"):
        zk.load(tmp_path)


@pytest.mark.parametrize(
    "uncertainty,transform",
    [
        (zk.uncertainty.native(), zk.transforms.scale(by="id")),
        (zk.uncertainty.bootstrap(n=30), zk.transforms.diff()),
        (zk.uncertainty.conformal(), zk.transforms.auto_diff()),
    ],
)
def test_intervals_and_stages(tmp_path, uncertainty, transform):
    p = zk.datasets.synthetic(3, length=30, h=3).train
    fc = zk.Forecaster(
        {"last": zk.models.Naive(transforms=[transform])},
        preprocessing=[zk.preprocessing.outliers(zk.outliers.hampel(5))],
        adjustments=[zk.adjustments.clip(lower=0), zk.adjustments.round(2)],
        uncertainty=uncertainty,
    )
    fit = fc.fit(p, 3, [0.25, 0.75])
    expected = fit.predict()
    fit.save(tmp_path)
    loaded = zk.load(tmp_path)
    assert loaded.spec.models["last"].transforms == (transform,)
    assert loaded.spec.preprocessing == fc.preprocessing
    assert loaded.spec.uncertainty == uncertainty
    assert_frame_equal(loaded.predict(), expected)
    loaded.save(tmp_path)
    assert json.loads((tmp_path / "versions.json").read_text())["format"] == "2"
    assert_frame_equal(zk.load(tmp_path).predict(), expected)


def test_metric_formulas_survive_renaming(tmp_path):
    metrics = [
        zk.metrics.mase(2),
        zk.metrics.rmsse(2).replace(name="weekly"),
        zk.metrics.skill("last"),
        zk.Metric("rmsse", pl.col("pred").max(), season=2),
    ]
    models = {
        f"blend{i}": zk.models.Ensemble("last", metric=score) for i, score in enumerate(metrics)
    }
    fc = zk.Forecaster({"last": zk.models.Naive(), **models})
    fc.fit(zk.datasets.air_passengers().train, 2).save(tmp_path)
    restored = zk.load(tmp_path).spec.models
    for i, expected in enumerate(metrics):
        actual = restored[f"blend{i}"].metric
        assert type(actual) is type(expected)
        assert actual.name == expected.name
        assert actual.expr.meta.eq(expected.expr)


def test_ensemble_snapshot(tmp_path):
    p = zk.datasets.synthetic(3, length=30, h=2).train
    scale = zk.transforms.scale(by="id")
    score = zk.metrics.mase(2)
    fc = zk.Forecaster(
        {
            "last": zk.models.Naive(transforms=[scale]),
            "average": zk.models.HistoricAverage(),
            "best": zk.models.Ensemble("last", "average", method="best", metric=score),
        }
    )
    fit = fc.fit(p, 2)
    fit.save(tmp_path)
    restored = zk.load(tmp_path)
    assert_frame_equal(restored.predict(), fit.predict())
    assert_frame_equal(restored.spec.forecast(p, 2), fit.predict())


def test_nested_estimators_and_scopes(tmp_path):
    sklearn = pytest.importorskip("sklearn.linear_model")
    feature = zk.window(zk.lag("y", 1).mean().alias("mean"), 2)
    model = zk.models.Hurdle(sklearn.LogisticRegression(), sklearn.Ridge(), features=[feature])
    p = zk.datasets.synthetic(3, length=30, h=2).train
    fit = zk.Forecaster({"hurdle": model}).fit(p, 2)
    fit.save(tmp_path)
    loaded = zk.load(tmp_path)
    assert_frame_equal(loaded.predict(), fit.predict())
    assert_frame_equal(loaded.predict(data=p), fit.predict())
    assert_frame_equal(loaded.spec.forecast(p, 2), fit.predict())


@pytest.mark.parametrize(
    "library,suffix",
    [("lightgbm", "txt"), ("catboost", "cbm"), ("xgboost", "ubj"), ("flax", "msgpack")],
)
def test_native_model_files(tmp_path, library, suffix):
    package = pytest.importorskip(library)
    if library == "flax":
        pytest.importorskip("optax")
        model = zk.models.MLP(context=4, max_updates=1, batch_size=4, device="cpu")
    else:
        if library == "lightgbm":
            estimator = package.LGBMRegressor(
                n_estimators=2, min_child_samples=2, n_jobs=1, verbosity=-1
            )
        elif library == "xgboost":
            estimator = package.XGBRegressor(n_estimators=2, n_jobs=1)
        else:
            estimator = package.CatBoostRegressor(
                iterations=2, thread_count=1, verbose=False, allow_writing_files=False
            )
        model = zk.models.Direct(estimator, features=[zk.lag("y", 1)])
    f = zk.Forecaster({"forecast": model}).fit(zk.datasets.synthetic(2, length=30, h=2).train, 2)
    result = f.predict()
    f.save(tmp_path)
    assert list((tmp_path / "models" / "forecast").glob(f"*.{suffix}"))
    assert_frame_equal(result, zk.load(tmp_path).predict())


def test_old_neural_weight_files_explain_required_refit(tmp_path):
    from zukunft.forecaster.persistence import load_native

    with pytest.raises(ValueError, match="Refit the neural model"):
        load_native("torch", tmp_path / "weights.pt", [])
