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


@pytest.mark.parametrize(
    "library,suffix",
    [("lightgbm", "txt"), ("catboost", "cbm"), ("xgboost", "ubj"), ("torch", "pt")],
)
def test_native_model_files(tmp_path, library, suffix):
    package = pytest.importorskip(library)
    if library == "torch":
        pytest.importorskip("lightning")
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
