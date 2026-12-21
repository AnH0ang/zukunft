"""Regression cases for distributions, paths and preprocessing."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk
from zukunft.models import statistical


@pytest.mark.parametrize("name", statistical.__all__)
def test_trajectory_shape_and_reproducibility(name: str):
    p = zk.datasets.synthetic(n_series=1, length=64, h=4, season=4).train
    fitted = zk.Forecaster({name: getattr(statistical, name)(season=4)}).fit(p, 4)
    paths = fitted.sample(5, seed=3)
    assert len(paths) == 20
    assert paths["pred"].is_finite().all()
    assert_frame_equal(paths, fitted.sample(5, seed=3))


def panel(end: int = 20) -> zk.Panel:
    return zk.Panel(
        pl.DataFrame(
            {
                "id": ["A"] * end + ["B"] * end,
                "t": list(range(end)) * 2,
                "y": [float(i**2 * scale) for scale in (1, 2) for i in range(end)],
            }
        ),
        keys="id",
        time="t",
        target="y",
        freq="1i",
    )


def test_difference_bootstrap_path_integrates_each_sample_once():
    m = zk.models.Naive(transforms=[zk.transforms.diff()])
    f = zk.Forecaster({"diff": m}, uncertainty=zk.uncertainty.bootstrap(10)).fit(panel(), 3)
    # First differences are odd integers and one-step innovations equal two.
    paths = f.sample(4)
    for i, scale in [("A", 1), ("B", 2)]:
        path = paths.filter((pl.col("id") == i) & (pl.col("sample") == 0))
        np.testing.assert_array_equal(path["pred"], np.arange(20, 23) ** 2 * scale)
    pred = f.predict(quantiles=[0.1, 0.9])
    np.testing.assert_array_equal(pred["q0.1"], pred["q0.9"])
    newer = f.sample(2, data=panel(22))
    np.testing.assert_array_equal(
        newer.filter((pl.col("sample") == 0) & (pl.col("id") == "A"))["pred"],
        np.arange(22, 25) ** 2,
    )


def test_log_draws_are_inverted_before_adjustments():
    m = zk.models.Naive(transforms=[zk.transforms.log1p()])
    f = zk.Forecaster(
        {"m": m},
        uncertainty=zk.uncertainty.bootstrap(12),
        adjustments=[zk.adjustments.clip(0, 2000)],
    ).fit(panel(), 3)
    paths = f.sample(12, seed=8)
    assert_frame_equal(paths, f.sample(12, seed=8))
    # Every error on the log scale is a log-ratio of consecutive (1+y) values.
    ratios = (np.arange(1, 20) ** 2 + 1) / (np.arange(19) ** 2 + 1)
    first = paths.filter((pl.col("step") == 1) & (pl.col("id") == "A"))["pred"].to_numpy()
    np.testing.assert_allclose(
        np.min(abs((first[:, None] + 1) / 362 - ratios), axis=1), 0, atol=1e-10
    )
    assert paths["pred"].max() <= 2000


def test_conformal_differences_and_static_pooling():
    m = zk.models.Naive(transforms=[zk.transforms.diff()])
    f = zk.Forecaster({"m": m}, uncertainty=zk.uncertainty.conformal(cv=4)).fit(panel(), 2)
    point = f.predict(quantiles=[0.25, 0.75])
    assert (point["q0.25"] <= point["pred"]).all()
    assert (point["q0.75"] >= point["pred"]).all()
    assert len(f.sample(3)) == 12
    with pytest.raises(ValueError, match="residual"):
        f.predict(quantiles=[0.01, 0.99])


def test_conformal_clipping_with_independent_samples():
    f = zk.Forecaster(
        {"m": zk.models.Naive()},
        uncertainty=zk.uncertainty.conformal(cv=5, by="id"),
        adjustments=[zk.adjustments.clip(0, 400), zk.adjustments.round()],
    ).fit(panel(), 2)
    forecast = f.predict(quantiles=[0.2, 0.8])
    assert forecast["q0.8"].max() <= 400
    assert forecast["q0.2"].min() >= 0
    paths = f.sample(50, dependence="independent", seed=3)
    assert paths["pred"].max() <= 400
    assert paths["pred"].min() >= 0
    assert paths["pred"].equals(paths["pred"].round())


def test_conformal_joint_paths_reconcile():
    hier = zk.Hierarchy([], ["id"])
    p = panel().aggregate(hier)
    f = zk.Forecaster(
        {"m": zk.models.Naive()},
        uncertainty=zk.uncertainty.conformal(cv=4),
        adjustments=[zk.adjustments.reconcile(hier)],
    ).fit(p, 2)
    paths = f.sample(8)
    sums = paths.group_by("level", "sample", "step").agg(pl.col("pred").sum())
    spread = sums.group_by("sample", "step").agg(pl.col("pred").std().alias("spread"))
    assert spread["spread"].max() < 1e-10


def test_bootstrap_joint_by_date_on_uneven_history():
    p = panel()
    p = p.replace(frame=p.frame.filter((pl.col("id") == "A") | (pl.col("t") >= 4)))
    f = zk.Forecaster({"n": zk.models.Naive()}).fit(p, 3)
    paths = f.sample(7, seed=12).sort("id", "sample", "step")
    a, b = paths.partition_by("id")
    np.testing.assert_allclose(a["pred"] * 2, b["pred"])
    a, b = (
        f.sample(7, seed=12, dependence="independent")
        .sort("id", "sample", "step")
        .partition_by("id")
    )
    assert not np.array_equal(a["pred"] * 2, b["pred"])
