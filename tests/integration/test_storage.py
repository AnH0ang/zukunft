"""Round trips for fitted procedures, input snapshots and native model files."""

import json

import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.base import batches, contracts, expressions
from zukunft.models.serialization import load_native


@pytest.mark.parametrize(
    "original, current",
    [
        (contracts.Capabilities, zk.Capabilities),
        (zk.base.Capabilities, zk.Capabilities),
        (contracts.LocalModel, zk.LocalModel),
        (contracts.GlobalModel, zk.GlobalModel),
        (batches.Batch, zk.Batch),
        (expressions.kernel, zk.models.kernel),
        (expressions.recency, zk.recency),
    ],
    ids=[
        "contracts-capabilities",
        "base-capabilities",
        "local",
        "global",
        "batch",
        "kernel",
        "recency",
    ],
)
def test_saved_extension_imports_still_resolve(original, current):
    assert original is current


@pytest.fixture
def saved_snapshot(tmp_path, synthetic):
    source = tmp_path / "source.parquet"
    synthetic.train.frame.sink_parquet(source)
    history = synthetic.train.replace(frame=pl.scan_parquet(source))
    model = zk.models.Residual(zk.models.Naive(), zk.models.Naive())
    fitted = zk.Forecaster({"both": model}).fit(history, 2)
    expected = fitted.predict()

    target = tmp_path / "saved"
    fitted.save(target)
    source.unlink()
    return target, expected


def test_nested_model_is_independent_of_original_parquet(saved_snapshot, synthetic):
    target, expected = saved_snapshot

    restored = zk.load(target)

    assert_frame_equal(restored.predict(), expected)
    assert_frame_equal(restored.predict(data=synthetic.train), expected)


@pytest.fixture
def saved_model(naive, synthetic, tmp_path):
    naive.fit(synthetic.train, 2).save(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "field, value, error",
    [("polars", "1.0", r"polars==1\.0"), ("format", "future", "Unknown saved model format")],
    ids=["polars-version", "file-format"],
)
def test_incompatible_versions_are_rejected(saved_model, field, value, error):
    versions = saved_model / "versions.json"
    stamp = json.loads(versions.read_text())
    stamp[field] = value
    versions.write_text(json.dumps(stamp))

    with pytest.raises(ValueError, match=error):
        zk.load(saved_model)


@pytest.mark.parametrize("kind", ["unknown", "catboost", "torch"])
def test_native_loader_rejects_unrecognized_or_incomplete_metadata(tmp_path, kind):
    with pytest.raises(ValueError, match=f"Unknown saved model format '{kind}'"):
        load_native(kind, tmp_path, ())


@pytest.fixture
def conformal_fit():
    train = zk.datasets.synthetic(3, length=30, h=3).train
    model = zk.models.Naive(transforms=[zk.transforms.auto_diff()])
    forecaster = zk.Forecaster(
        {"last": model},
        preprocessing=[zk.preprocessing.outliers(zk.outliers.hampel(5))],
        adjustments=[zk.adjustments.clip(lower=0), zk.adjustments.round(2)],
        uncertainty=zk.uncertainty.conformal(),
    )
    return forecaster.fit(train, 3, [0.25, 0.75])


def test_restored_pipeline_preserves_calibrated_intervals(conformal_fit, tmp_path):
    expected = conformal_fit.predict()

    conformal_fit.save(tmp_path)
    result = zk.load(tmp_path).predict()

    assert_frame_equal(result, expected)


def test_restored_ensemble_preserves_metric_name_and_expression(synthetic, tmp_path):
    metric = zk.metrics.rmsse(2).replace(name="weekly")
    models = {"last": zk.models.Naive(), "blend": zk.models.Ensemble("last", metric=metric)}
    fitted = zk.Forecaster(models).fit(synthetic.train, 2)

    fitted.save(tmp_path)
    restored = zk.load(tmp_path).spec.models["blend"].metric

    assert restored.name == metric.name
    assert restored.expr.meta.eq(metric.expr)


@pytest.fixture
def stack():
    linear = pytest.importorskip("sklearn.linear_model")
    return zk.Forecaster(
        {
            "last": zk.models.Naive(),
            "mean": zk.models.HistoricAverage(),
            "stack": zk.models.Stack("last", "mean", meta=linear.Ridge(), cv=2),
        }
    )


def test_restored_stack_reproduces_meta_predictions(stack, synthetic, tmp_path):
    fitted = stack.fit(synthetic.train, 2)
    expected = fitted.predict()

    fitted.save(tmp_path)

    assert_frame_equal(zk.load(tmp_path).predict(), expected)


def test_restored_hurdle_preserves_estimators_and_window_scope(synthetic, tmp_path):
    linear = pytest.importorskip("sklearn.linear_model")
    feature = zk.window(zk.lag("y", 1).mean().alias("mean"), 2)
    model = zk.models.Hurdle(linear.LogisticRegression(), linear.Ridge(), features=[feature])
    fitted = zk.Forecaster({"hurdle": model}).fit(synthetic.train, 2)
    expected = fitted.predict()

    fitted.save(tmp_path)
    restored = zk.load(tmp_path)

    assert_frame_equal(restored.predict(data=synthetic.train), expected)


BOOSTERS = [
    (
        "lightgbm",
        "LGBMRegressor",
        "txt",
        dict(n_estimators=2, min_child_samples=2, n_jobs=1, verbosity=-1),
    ),
    ("xgboost", "XGBRegressor", "ubj", dict(n_estimators=2, n_jobs=1)),
    (
        "catboost",
        "CatBoostRegressor",
        "cbm",
        dict(iterations=2, thread_count=1, verbose=False, allow_writing_files=False),
    ),
]


@pytest.fixture(params=BOOSTERS, ids=lambda case: case[0])
def booster(request):
    library, name, suffix, options = request.param
    estimator = getattr(pytest.importorskip(library), name)(**options)
    return zk.models.Direct(estimator, features=[zk.lag("y", 1)]), suffix


def test_booster_round_trip_uses_native_format(booster, synthetic, tmp_path):
    model, suffix = booster
    fitted = zk.Forecaster({"forecast": model}).fit(synthetic.train, 2)
    expected = fitted.predict()

    fitted.save(tmp_path)

    assert list((tmp_path / "models" / "forecast").glob(f"*.{suffix}"))
    assert_frame_equal(zk.load(tmp_path).predict(), expected)
