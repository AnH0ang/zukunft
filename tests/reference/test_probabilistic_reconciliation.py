"""Small analytic examples of coherent hierarchical distributions."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk

HIER = zk.Hierarchy([], ["id"])


def _fit(intervals, method="bottom_up", covariance="diagonal"):
    # The two walks have opposite innovations of magnitude 1, 2, ..., 7.
    # Their total is constant and each one-step RMS error is sqrt(20).
    data = pl.DataFrame(
        {
            "id": ["a"] * 8 + ["b"] * 8,
            "t": list(range(8)) * 2,
            "y": [10, 11, 13, 16, 20, 25, 31, 38, 100, 99, 97, 94, 90, 85, 79, 72],
        }
    )
    panel = zk.Panel(data.reverse(), keys="id", time="t", target="y", freq="1i")
    stage = zk.adjustments.reconcile(
        HIER, method, intervals_method=intervals, covariance_type=covariance
    )
    return zk.Forecaster({"m": zk.models.Naive()}, adjustments=[stage]).fit(
        panel.aggregate(HIER), 2
    )


def _values(draws, node):
    return (
        draws.filter(pl.col("id").eq_missing(node))
        .sort("sample", "step")["pred"]
        .to_numpy()
        .reshape(-1, 2)
    )


def test_gaussian_ols_variance_matches_analytic_projection():
    paths = _fit("normality", "ols").sample(8000, seed=2)
    # OLS projection onto total = a + b has first row (2,1,1) / 3.
    # With diagonal covariance (0,20,20) the variance is 40/9 per step.
    total = _values(paths, None)
    np.testing.assert_allclose(total, _values(paths, "a") + _values(paths, "b"))
    np.testing.assert_allclose(total.mean(axis=0), [110, 110], atol=0.1)
    np.testing.assert_allclose(total.var(axis=0), [40 / 9, 80 / 9], rtol=0.05)


def test_empirical_correlation_can_cancel_all_aggregate_uncertainty():
    draws = _fit("normality", covariance="full").sample(24, seed=8)
    np.testing.assert_allclose(_values(draws, None), 110, atol=1e-8)
    assert np.std(_values(draws, "a")) > 1


def test_bootstrap_retains_consecutive_joint_errors():
    draws = _fit("bootstrap").sample(48, seed=1)
    errors = _values(draws, "a") - 38
    np.testing.assert_array_equal(errors[:, 1] - errors[:, 0], np.ones(48))
    np.testing.assert_array_equal(np.unique(errors[:, 0]), np.arange(1, 7))
    np.testing.assert_array_equal(_values(draws, "b") - 72, -errors)
    np.testing.assert_array_equal(_values(draws, None), np.full((48, 2), 110))


def test_permbu_restores_opposite_ranks_and_preserves_every_marginal_draw():
    original = _fit("normality").sample(7, seed=5)
    draws = _fit("permbu").sample(7, seed=5)
    for node in ("a", "b"):
        np.testing.assert_allclose(
            np.sort(_values(draws, node), axis=0), np.sort(_values(original, node), axis=0)
        )
    a, b = _values(draws, "a"), _values(draws, "b")
    np.testing.assert_array_equal(a.argsort(axis=0), b.argsort(axis=0)[::-1])
    np.testing.assert_allclose(_values(draws, None), a + b)


@pytest.mark.parametrize("method", ["bootstrap", "normality", "permbu"])
def test_native_quantiles_summarize_reconciled_draws(method):
    fitted = _fit(method)
    pred = fitted.predict(quantiles=[0.1, 0.9]).filter(level="total").sort("step")
    draws = _values(fitted.sample(500), None)
    np.testing.assert_allclose(
        pred.select("q0.1", "q0.9"), np.quantile(draws, [0.1, 0.9], axis=0).T
    )
