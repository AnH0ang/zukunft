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


def test_nested_snapshot_survives_removal_of_source_data(two_series, tmp_path):
    train = two_series.train
    source = tmp_path / "source.parquet"
    train.frame.sink_parquet(source)
    scanned = train.replace(frame=pl.scan_parquet(source))
    model = zk.models.Residual(zk.models.Naive(), zk.models.Naive())
    fit = zk.Forecaster({"both": model}).fit(scanned, two_series.h)
    expected = fit.predict()
    target = tmp_path / "saved"

    fit.save(target)
    source.unlink()
    loaded = zk.load(target)

    assert_frame_equal(loaded.predict(), expected)
    assert_frame_equal(loaded.predict(data=train), expected)


@pytest.fixture(scope="module")
def history():
    return zk.datasets.synthetic(n_series=1, length=24, h=2).train


@pytest.mark.parametrize(
    "key, value, error",
    [
        ("polars", "1.0", "polars==1.0"),
        ("format", "future", "Unknown saved model format"),
    ],
    ids=["polars-version", "snapshot-format"],
)
def test_load_rejects_incompatible_versions(history, naive_forecaster, tmp_path, key, value, error):
    fit = naive_forecaster.fit(history, 2)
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


def test_saved_ensemble_preserves_metric(history, tmp_path):
    metric = zk.metrics.rmsse(2).replace(name="weekly")
    fc = zk.Forecaster(
        {"last": zk.models.Naive(), "blend": zk.models.Ensemble("last", metric=metric)}
    )
    fit = fc.fit(history, 2)

    fit.save(tmp_path)
    restored = zk.load(tmp_path).spec.models["blend"].metric

    assert restored.name == metric.name
    assert restored.expr.meta.eq(metric.expr)


def test_nested_estimators_and_scopes(three_series, tmp_path):
    sklearn = pytest.importorskip("sklearn.linear_model")
    feature = zk.window(zk.lag("y", 1).mean().alias("mean"), 2)
    model = zk.models.Hurdle(sklearn.LogisticRegression(), sklearn.Ridge(), features=[feature])
    fit = zk.Forecaster({"hurdle": model}).fit(three_series.train, three_series.h)

    fit.save(tmp_path)
    loaded = zk.load(tmp_path)

    assert_frame_equal(loaded.predict(data=three_series.train), fit.predict())


@pytest.fixture(
    params=[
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
    ids=lambda backend: backend[0],
)
def native_estimator(request):
    library, name, options, suffix = request.param
    package = pytest.importorskip(library)
    return getattr(package, name)(**options), suffix


def test_boosting_models_use_native_files(two_series, native_estimator, tmp_path):
    estimator, suffix = native_estimator
    model = zk.models.Direct(estimator, features=[zk.lag("y", 1)])
    fit = zk.Forecaster({"forecast": model}).fit(two_series.train, two_series.h)

    fit.save(tmp_path)

    assert list((tmp_path / "models" / "forecast").glob(f"*.{suffix}"))
    assert_frame_equal(zk.load(tmp_path).predict(), fit.predict())
