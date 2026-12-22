"""Model payloads, portable input snapshots and version checks."""

import json

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.base import batches, contracts, expressions
from zukunft.models.serialization import load_native


def test_original_extension_paths_resolve_to_the_same_types_for_saved_models():
    assert contracts.Capabilities is zk.base.Capabilities is zk.Capabilities
    assert contracts.LocalModel is zk.LocalModel
    assert contracts.GlobalModel is zk.GlobalModel
    assert batches.Batch is zk.Batch
    assert expressions.kernel is zk.models.kernel
    assert expressions.recency is zk.recency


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

    assert_frame_equal(loaded.predict(), result)
    assert_frame_equal(loaded.predict(data=p), result)


@pytest.mark.parametrize(
    "key, value, error",
    [
        ("polars", "1.0", "polars==1.0"),
        ("format", "future", "Unknown saved model format"),
    ],
)
def test_load_rejects_incompatible_versions(tmp_path, key, value, error):
    fit = zk.Forecaster({"last": zk.models.Naive()}).fit(zk.datasets.synthetic(1, 24, h=2).train, 2)
    fit.save(tmp_path)
    versions = tmp_path / "versions.json"
    stamp = json.loads(versions.read_text())
    versions.write_text(json.dumps({**stamp, key: value}))

    with pytest.raises(ValueError, match=error):
        zk.load(tmp_path)


def test_unknown_native_model_format(tmp_path):
    with pytest.raises(ValueError, match="Unknown saved model format"):
        load_native("unknown", tmp_path, ())


def test_saved_conformal_intervals(tmp_path):
    p = zk.datasets.synthetic(3, length=30, h=3).train
    fc = zk.Forecaster(
        {"last": zk.models.Naive(transforms=[zk.transforms.auto_diff()])},
        preprocessing=[zk.preprocessing.outliers(zk.outliers.hampel(5))],
        adjustments=[zk.adjustments.clip(lower=0), zk.adjustments.round(2)],
        uncertainty=zk.uncertainty.conformal(),
    )
    fit = fc.fit(p, 3, [0.25, 0.75])

    fit.save(tmp_path)

    assert_frame_equal(zk.load(tmp_path).predict(), fit.predict())


def test_saved_ensemble_preserves_metric(tmp_path):
    metric = zk.metrics.rmsse(2).replace(name="weekly")
    fc = zk.Forecaster(
        {"last": zk.models.Naive(), "blend": zk.models.Ensemble("last", metric=metric)}
    )
    fit = fc.fit(zk.datasets.synthetic(1, 24, h=2).train, 2)

    fit.save(tmp_path)
    restored = zk.load(tmp_path).spec.models["blend"].metric

    assert restored.name == metric.name
    assert restored.expr.meta.eq(metric.expr)


def test_nested_estimators_and_scopes(tmp_path):
    sklearn = pytest.importorskip("sklearn.linear_model")
    feature = zk.window(zk.lag("y", 1).mean().alias("mean"), 2)
    model = zk.models.Hurdle(sklearn.LogisticRegression(), sklearn.Ridge(), features=[feature])
    p = zk.datasets.synthetic(3, length=30, h=2).train
    fit = zk.Forecaster({"hurdle": model}).fit(p, 2)
    fit.save(tmp_path)
    loaded = zk.load(tmp_path)
    assert_frame_equal(loaded.predict(data=p), fit.predict())


@pytest.mark.parametrize(
    "library, name, options, suffix",
    [
        (
            "lightgbm",
            "LGBMRegressor",
            dict(n_estimators=2, min_child_samples=2, n_jobs=1, verbosity=-1),
            "txt",
        ),
        ("xgboost", "XGBRegressor", dict(n_estimators=2, n_jobs=1), "ubj"),
        (
            "catboost",
            "CatBoostRegressor",
            dict(iterations=2, thread_count=1, verbose=False, allow_writing_files=False),
            "cbm",
        ),
    ],
)
def test_boosting_models_use_native_files(tmp_path, library, name, options, suffix):
    package = pytest.importorskip(library)
    estimator = getattr(package, name)(**options)
    model = zk.models.Direct(estimator, features=[zk.lag("y", 1)])
    fit = zk.Forecaster({"forecast": model}).fit(zk.datasets.synthetic(2, length=30, h=2).train, 2)

    fit.save(tmp_path)

    assert list((tmp_path / "models" / "forecast").glob(f"*.{suffix}"))
    assert_frame_equal(zk.load(tmp_path).predict(), fit.predict())
