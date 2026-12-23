"""Validation and nested hierarchy sampling."""

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

import zukunft as zk


@pytest.mark.parametrize(
    "change, error",
    [
        ({"intervals_method": "bad"}, "intervals_method"),
        ({"covariance_type": "bad"}, "covariance_type"),
        ({"covariance_type": "full"}, "normality"),
        ({"method": "ols", "intervals_method": "permbu"}, "bottom_up"),
    ],
)
def test_invalid_combinations(change, error):
    stage = zk.adjustments.reconcile(zk.Hierarchy([], ["id"]))
    with pytest.raises(ValueError, match=error):
        stage.replace(**change)


def test_permbu_requires_nested_groups():
    crossed = zk.Hierarchy([], ["region"], ["category"], ["region", "category"])
    with pytest.raises(ValueError, match="nested"):
        zk.adjustments.reconcile(crossed, intervals_method="permbu")


@pytest.fixture
def hierarchy():
    return zk.Hierarchy([], ["region"], ["region", "item"])


@pytest.fixture
def data(hierarchy):
    frame = pl.DataFrame(
        {
            "region": np.repeat(["r", "s"], 16),
            "item": np.tile(np.repeat(["a", "b"], 8), 2),
            "t": np.tile(np.arange(8), 4),
            "y": np.random.default_rng(42).normal(1, 4, size=32),
        }
    )
    panel = zk.Panel(frame, keys=["region", "item"], time="t", target="y", freq="1i")
    return panel.aggregate(hierarchy)


@pytest.mark.parametrize("intervals", ["permbu", "normality", "bootstrap"])
def test_every_path_sums_at_both_levels(data, hierarchy, intervals, tmp_path):
    stage = zk.adjustments.reconcile(
        hierarchy,
        nonnegative=True,
        intervals_method=intervals,
        covariance_type="shrink" if intervals == "normality" else "diagonal",
    )
    fitted = zk.Forecaster(
        {"n": zk.models.Naive(), "mean": zk.models.HistoricAverage()}, adjustments=[stage]
    ).fit(data, 2)
    draws = fitted.sample(23, seed=22)
    assert draws["pred"].min() >= 0
    by = ["model", "step", "sample"]
    totals = draws.pivot(on="level", index=by, values="pred", aggregate_function="sum")
    np.testing.assert_allclose(totals["total"], totals["region"])
    regional = (
        draws.filter(pl.col("region").is_not_null())
        .rename({"region": "key"})
        .pivot(on="level", index=[*by, "key"], values="pred", aggregate_function="sum")
    )
    np.testing.assert_allclose(regional["region/item"], regional["region"])
    fitted.save(tmp_path)
    assert_frame_equal(zk.load(tmp_path).sample(23, seed=22), draws)


def test_sampling_requires_sufficient_shared_errors(data, hierarchy):
    stage = zk.adjustments.reconcile(hierarchy, intervals_method="bootstrap")
    fc = zk.Forecaster({"m": zk.models.Naive()}, adjustments=[stage])
    with pytest.raises(ValueError, match="residual block"):
        fc.fit(data, 8).sample(5)
    permbu = fc.replace(adjustments=[stage.replace(intervals_method="permbu")])
    with pytest.raises(ValueError, match="joint sampling"):
        permbu.fit(data, 1).sample(5, dependence="independent")
    with pytest.raises(ValueError, match="two aligned"):
        permbu.fit(data.as_of(1), 1).sample(5)
    with pytest.raises(ValueError, match="default uncertainty"):
        fc.replace(uncertainty=zk.uncertainty.bootstrap()).fit(data, 1).sample(5)


def test_empty_or_invalid_native_forecasts(data, hierarchy, monkeypatch):
    stage = zk.adjustments.reconcile(hierarchy, intervals_method="normality")
    fitted = zk.Forecaster({"m": zk.models.Naive()}, adjustments=[stage]).fit(data, 2)
    raw = fitted.predict_raw(fitted._history, 2, (0.1, 0.9))
    monkeypatch.setattr(type(fitted), "predict_raw", lambda *_: raw.clear())
    empty = fitted.sample(3)
    assert empty.is_empty()
    assert "sample" in empty and "q0.1" not in empty
    bad = raw.with_columns(pl.col("q0.1").sub(1).alias("q0.9"))
    monkeypatch.setattr(type(fitted), "predict_raw", lambda *_: bad)
    with pytest.raises(ValueError, match="ordered native"):
        fitted.sample(3)
