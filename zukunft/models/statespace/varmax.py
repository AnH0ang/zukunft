"""Gaussian vector autoregressions with moving-average errors and shared regressors."""

from __future__ import annotations

import numpy as np
from attrs import field, frozen, validators

from zukunft.models.multivariate.base import lag_matrix

from .base import StateSpace, System, Window, orders


def covariance_start(errors: np.ndarray, kind: str) -> np.ndarray:
    """Initialize innovation scales or the lower triangle of their Cholesky factor."""
    cov = errors.T @ errors / len(errors)
    k = len(cov)
    cov += np.eye(k) * max(1.0, float(np.trace(cov)) / k) * 1e-8
    if kind == "scalar":
        return np.sqrt([np.diag(cov).mean()])
    if kind == "diagonal":
        return np.sqrt(np.diag(cov))
    return np.linalg.cholesky(cov)[np.tril_indices(k)]


def covariance(params: np.ndarray, k: int, kind: str) -> np.ndarray:
    """Build a positive semidefinite covariance from unconstrained parameters."""
    if kind == "scalar":
        return np.eye(k) * params[0] ** 2
    if kind == "diagonal":
        return np.diag(params**2)
    lower = np.zeros((k, k))
    lower[np.tril_indices(k)] = params
    return lower @ lower.T


def companion(params: np.ndarray, k: int, order: int) -> np.ndarray:
    """Form a stationary block companion matrix for a lag polynomial."""
    if order == 0:
        return np.zeros((k, k))
    size = k * order
    transition = np.eye(size, k=-k)
    transition[:k] = params.reshape(k, size)
    # Scaling the coefficients at lag i by c**i scales every companion root by c.
    # Keep interior coefficients unchanged and map the outer radii smoothly below one.
    radius = np.abs(np.linalg.eigvals(transition)).max()
    if radius > 0.9:
        c = (0.9 + 0.0999999 * np.tanh((radius - 0.9) * 10)) / radius
        transition[:k] *= np.repeat(c ** np.arange(1, order + 1), k)
    return transition


@frozen
class VARMAX(StateSpace):
    """Estimate a vector ARMA model on aligned targets by maximum likelihood.

    Each target can depend on past values and past innovations of every
    series, along with a trend and known regressors. A Kalman filter
    estimates the joint state from the observations. Forecasts carry that
    state forward with future innovations set to their mean of zero.

    Parameters
    ----------
    order
        Autoregressive and moving-average orders. When both are positive,
        different coefficients can describe the same process.
    trend
        Choose no trend ("n"), a constant ("c"), linear time ("t") or both ("ct").
    error_cov_type
        Use "unstructured" or "diagonal" innovation covariance.
    measurement_error
        Estimate independent observation noise for each series.
    known
        Numeric regressors shared by all series through the forecast horizon.
    transforms
        Stages applied before fitting and reversed after forecasting.
    fit_kwargs
        Optimizer settings such as maxiter and tol.

    Returns
    -------
    VARMAX
        A joint model specification for a Forecaster.

    References
    ----------
    [E. J. Hannan et al. (1980). "Estimation of vector ARMAX
    models"](https://doi.org/10.1016/0047-259X(80)90050-0).
    """

    order: tuple[int, int] = field(default=(1, 0), converter=tuple, validator=orders(2))
    trend: str = field(default="c", validator=validators.in_(("n", "c", "t", "ct")))
    error_cov_type: str = field(
        default="unstructured", validator=validators.in_(("unstructured", "diagonal"))
    )
    measurement_error: bool = field(default=False, validator=validators.instance_of(bool))
    multivariate: bool = field(default=True, init=False)

    def __attrs_post_init__(self) -> None:
        """Check that the model has dynamics."""
        if not any(self.order):
            raise ValueError("VARMAX needs at least one positive order")

    def _regressors(self, x: np.ndarray | None, start: int, n: int) -> np.ndarray:
        columns: list[np.ndarray] = [np.empty((n, 0))] if x is None else [x]
        if "c" in self.trend:
            columns.append(np.ones(n))
        if "t" in self.trend:
            columns.append(np.arange(start + 1, start + n + 1))
        return np.column_stack(columns)

    def estimate(self, window: Window) -> np.ndarray:
        """Initialize from a conditional VAR fit, then maximize the Gaussian likelihood."""
        y = window.y
        n, k = y.shape
        p, q = self.order
        regressors = self._regressors(window.x, 0, n)
        if n - max(p, q) <= k * (p + q) + regressors.shape[1]:
            raise ValueError("Too few observations for VARMAX, reduce the order or series count")
        lags = lag_matrix(y, np.arange(p, n), p)
        x = np.column_stack((lags, regressors[p:]))
        coef: np.ndarray = np.linalg.lstsq(x, y[p:], rcond=None)[0]
        errors: np.ndarray = y[p:] - x @ coef
        initial = [
            coef[: p * k].T.ravel(),
            np.zeros(q * k * k),
            coef[p * k :].ravel(),
            covariance_start(errors, self.error_cov_type),
        ]
        if self.measurement_error:
            initial.append(0.1 * covariance_start(errors, "diagonal"))
        return self.optimize(np.concatenate(initial), window, tol=1e-9)

    def system(
        self, params: np.ndarray, x: np.ndarray | None, start: int, n: int, k: int
    ) -> System:
        """Stack the current targets, lagged targets and lagged innovations."""
        p, q = self.order
        regressors = self._regressors(x, start, n)
        end_ar = p * k * k
        end_ma = end_ar + q * k * k
        end_coef = end_ma + regressors.shape[1] * k
        coefficients = params[end_ma:end_coef].reshape(-1, k)
        end_cov = len(params) - (k if self.measurement_error else 0)
        cov = covariance(params[end_coef:end_cov], k, self.error_cov_type)
        noise = np.diag(params[end_cov:] ** 2) if self.measurement_error else np.zeros((k, k))
        targets = max(1, p) * k
        size = targets + q * k
        design = np.eye(k, size)
        transition = np.zeros((size, size))
        transition[:targets, :targets] = companion(params[:end_ar], k, p)
        injection = design.T.copy()
        if q:
            # The MA polynomial has the opposite sign convention to the AR polynomial.
            transition[:k, targets:] = -companion(-params[end_ar:end_ma], k, q)[:k]
            transition[targets + k :, targets:-k] = np.eye((q - 1) * k)
            injection[targets : targets + k] = np.eye(k)
        state_cov = injection @ cov @ injection.T
        intercept = np.zeros((n, size))
        intercept[:, :k] = regressors @ coefficients
        initial = None
        if start == 0:
            # Under stationary initialization, the first transition's intercept
            # determines the unconditional mean of the first observation.
            mean: np.ndarray = np.linalg.solve(np.eye(size) - transition, intercept[min(1, n - 1)])
            initial = mean - intercept[0]
        return System(
            transition,
            design,
            state_cov,
            noise,
            initial_state=initial,
            state_intercept=intercept,
        )
