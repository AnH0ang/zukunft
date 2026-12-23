"""Dynamic factor analysis of aligned series with optional autoregressive errors."""

from __future__ import annotations

import numpy as np
from attrs import field, frozen, validators

from zukunft.models.multivariate.base import lag_matrix

from .base import StateSpace, System, Window, integer
from .varmax import companion, covariance, covariance_start


@frozen
class DynamicFactor(StateSpace):
    """Estimate latent factors driving aligned targets by maximum likelihood.

    Each series is a weighted sum of shared factors, known inputs and a
    series-specific error. The factors follow a vector autoregression, and
    each error can depend on its own past. A Kalman filter estimates these
    hidden states from all series and projects them forward together.

    Parameters
    ----------
    k_factors
        Number of shared factors. Use fewer factors than series.
    factor_order
        Autoregressive order of the joint factor process.
    error_order
        Autoregressive order of the error process for each series.
    error_cov_type
        Choose "scalar", "diagonal" or "unstructured" error covariance.
    known
        Numeric regressors shared by all series through the forecast horizon.
    transforms
        Stages applied before fitting and reversed after forecasting.
    fit_kwargs
        Optimizer settings such as maxiter and tol.

    Returns
    -------
    DynamicFactor
        A joint model specification for a Forecaster.

    References
    ----------
    [Mark W. Watson and Robert F. Engle (1983). "Alternative algorithms for
    the estimation of dynamic factor, mimic and varying coefficient regression
    models"](https://doi.org/10.1016/0304-4076(83)90066-0).
    """

    k_factors: int = field(default=1, validator=integer(1))
    factor_order: int = field(default=1, validator=integer(0))
    error_order: int = field(default=0, validator=integer(0))
    error_cov_type: str = field(
        default="diagonal", validator=validators.in_(("scalar", "diagonal", "unstructured"))
    )
    multivariate: bool = field(default=True, init=False)

    def estimate(self, window: Window) -> np.ndarray:
        """Start the latent factors from principal components of regression residuals."""
        y = window.y
        n, k = y.shape
        r, p, q = self.k_factors, self.factor_order, self.error_order
        if r >= k:
            raise ValueError("DynamicFactor needs fewer factors than series")
        if n <= max(r, (r + 1) * p, 2 * q, len(self.known)):
            raise ValueError("Too few observations for the DynamicFactor orders")
        x = window.x if window.x is not None else np.empty((n, 0))
        beta: np.ndarray = np.linalg.lstsq(x, y, rcond=None)[0]
        residuals: np.ndarray = y - x @ beta
        u, singular, v = np.linalg.svd(residuals, full_matrices=False)
        factors = u[:, :r] * np.sqrt(n)
        loadings = v[:r].T * (singular[:r] / np.sqrt(n))
        errors: np.ndarray = residuals - factors @ loadings.T
        lags = lag_matrix(factors, np.arange(p, n), p)
        dynamics: np.ndarray = np.linalg.lstsq(lags, factors[p:], rcond=None)[0]
        initial = [loadings.ravel(), beta.ravel(), dynamics.T.ravel()]
        if q:
            ar = np.empty((k, q))
            for i in range(k):
                lags = lag_matrix(errors[:, i : i + 1], np.arange(q, n), q)
                coefficients: np.ndarray = np.linalg.lstsq(lags, errors[q:, i], rcond=None)[0]
                ar[i] = coefficients
            initial.append(ar.ravel())
        initial.append(covariance_start(errors, self.error_cov_type))
        return self.optimize(np.concatenate(initial), window, tol=1e-9)

    def system(
        self, params: np.ndarray, x: np.ndarray | None, start: int, n: int, k: int
    ) -> System:
        """Construct the joint factor transition and separate series error recursions."""
        r, p, q = self.k_factors, self.factor_order, self.error_order
        end_loadings = k * r
        end_beta = end_loadings + len(self.known) * k
        end_factors = end_beta + p * r * r
        end_errors = end_factors + q * k
        cov = covariance(params[end_errors:], k, self.error_cov_type)
        size = max(1, p) * r
        transition = np.zeros((size + q * k, size + q * k))
        transition[:size, :size] = companion(params[end_beta:end_factors], r, p)
        state_cov = np.zeros_like(transition)
        state_cov[:r, :r] = np.eye(r)
        design = np.zeros((k, len(transition)))
        design[:, :r] = params[:end_loadings].reshape(k, r)
        if p == r == 1:
            # Scale the loading by the inverse stationary standard deviation.
            # This keeps the fitted parameter well conditioned near a unit root.
            design[:, 0] *= np.sqrt(1 - transition[0, 0] ** 2)
        if q:
            ar = params[end_factors:end_errors].reshape(k, q)
            for i in range(k):
                transition[size + i :: k, size + i :: k] = companion(ar[i], 1, q)
            design[:, size : size + k] = np.eye(k)
            state_cov[size : size + k, size : size + k] = cov
            cov = np.zeros((k, k))
        intercept = None
        if x is not None:
            intercept = x @ params[end_loadings:end_beta].reshape(-1, k)
        return System(transition, design, state_cov, cov, obs_intercept=intercept)
