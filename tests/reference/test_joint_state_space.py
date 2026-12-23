"""Joint Gaussian models compared with statsmodels 0.15.0."""

import numpy as np
import polars as pl
import pytest

import zukunft as zk
from zukunft.models import VARMAX, DynamicFactor
from zukunft.models.statespace.varmax import companion

LAGS = [0.35, 0.1, 0.05, -0.2, 0.1, 0.15, 0.25, -0.1]
CHOLESKY = [0.7, -0.2, 0.6]
LOADINGS = [0.8, 0.5, 0.4, 0.7, -0.6, 0.2]
ERROR_LAGS = [0.45, 0.25, 0.35, -0.1, 0.15, 0.3]


# Reference results are -results.llf / nobs and results.forecast(2) after
# VARMAX.filter or DynamicFactor.filter. Diagonal innovation and measurement
# scales are squared when passing variances to the reference implementation.
@pytest.mark.parametrize(
    "spec, k, params, nll, expected",
    [
        (
            VARMAX((0, 2), trend="ct", error_cov_type="diagonal", measurement_error=True),
            2,
            [*LAGS, 0.1, -0.1, 0.02, 0.03, 0.7, 0.6, 0.2, 0.3],
            2.214460900897689,
            [[0.3061736126, 0.3839686630], [0.6230381935, 0.4682602746]],
        ),
        (
            VARMAX((2, 0), trend="n"),
            2,
            [*LAGS, *CHOLESKY],
            1.7846036876610076,
            [[-0.2066320726, -0.1003438913], [-0.1378514261, -0.2075877881]],
        ),
        (
            DynamicFactor(factor_order=0, error_order=1, error_cov_type="scalar"),
            2,
            [0.8, 0.5, 0.3, -0.4, 0.7],
            2.4091575116975,
            [[-0.1179413552, -0.1087905549], [-0.0353824065, 0.0435162219]],
        ),
        (
            DynamicFactor(2, 2, 2, error_cov_type="unstructured"),
            3,
            [*LOADINGS, *LAGS, *ERROR_LAGS, *CHOLESKY, 0.14, 0.08, 0.54],
            3.0122696851165838,
            [
                [-0.2419835653, -0.0396433214, 0.0665047721],
                [-0.1816039697, -0.1009439806, -0.0097216192],
            ],
        ),
    ],
)
def test_joint_innovation_likelihood_and_forecasts(spec, k, params, nll, expected):
    t = np.arange(24)
    y = np.column_stack((np.sin(t * 0.44), np.cos(t * 0.21), np.sin(t * 0.13)))[:, :k]
    fitted = spec.system(np.array(params), None, 0, len(t), k)
    loss, _, prior = fitted.run(len(t), y=y)
    assert loss / len(t) == pytest.approx(nll, abs=1e-9)
    future = spec.system(np.array(params), None, len(t), 2, k)
    _, (pred, variance), _ = future.run(2, prior=prior)
    np.testing.assert_allclose(np.reshape(pred, (2, k)), expected, rtol=0, atol=1e-9)
    assert np.all(np.asarray(variance) > 0)


def test_factor_and_series_error_dynamics_are_estimated_together():
    rng = np.random.default_rng(42)
    factor = rng.normal(size=58)
    for i in range(1, len(factor)):
        factor[i] += 0.65 * factor[i - 1]
    y = np.outer(factor, [1, 0.6, -0.4]) + rng.normal(size=(58, 3)) * 0.3
    data = pl.DataFrame(
        {"id": np.repeat(range(3), 58), "time": np.tile(range(58), 3), "y": y.T.ravel()}
    )
    panel = zk.Panel(data, keys="id", time="time", target="y", freq="1i")
    spec = DynamicFactor(error_order=1, fit_kwargs={"maxiter": 200})
    result = zk.Forecaster({"factor": spec}).forecast(panel, 3)
    # DynamicFactor(k_factors=1, factor_order=1, error_order=1).fit(maxiter=200).forecast(3)
    expected = [
        [0.315174695, 0.150464690, 0.073085922],
        [0.249319822, 0.074183140, 0.046096530],
        [-0.097800516, -0.065173614, -0.029806812],
    ]
    np.testing.assert_allclose(result["pred"].to_numpy().reshape(3, 3), expected, atol=2e-4)


@pytest.mark.parametrize(
    "spec",
    [
        VARMAX((1, 1), trend="t", error_cov_type="diagonal", measurement_error=True),
        DynamicFactor(factor_order=0, error_order=1, error_cov_type="scalar"),
    ],
)
def test_estimation_with_lagged_innovations(spec):
    panel = zk.datasets.synthetic(n_series=3, length=34, h=3, seed=41).train
    fitted = zk.Forecaster({"joint": spec.replace(fit_kwargs={"maxiter": 5})}).fit(panel, 2)
    result = fitted.predict(h=3, quantiles=[0.1, 0.9], where=pl.col("id") == 1)
    assert len(result) == 3
    assert (result["q0.1"] < result["pred"]).all()
    assert (result["q0.9"] > result["pred"]).all()


@pytest.mark.parametrize(
    "spec, message",
    [
        (VARMAX((4, 2)), "Too few"),
        (DynamicFactor(k_factors=2), "fewer factors"),
        (DynamicFactor(factor_order=6), "Too few"),
    ],
)
def test_data_dependent_validation(spec, message):
    panel = zk.datasets.synthetic(n_series=2, length=12, h=2).train
    with pytest.raises(ValueError, match=message):
        zk.Forecaster({"joint": spec}).fit(panel, 2)


def test_multivariate_companion_is_stationary_for_unconstrained_parameters():
    transition = companion(np.asarray(LAGS) * 9, 2, 2)
    assert np.abs(np.linalg.eigvals(transition)).max() < 1
