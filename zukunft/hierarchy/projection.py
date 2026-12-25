"""Numerical routines for allocating forecasts and projecting aggregate discrepancies."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from scipy.sparse import csr_array


def shrink_covariance(errors: np.ndarray) -> np.ndarray:
    """Shrink the sample covariance toward its diagonal for MinT reconciliation."""
    centered = errors - errors.mean(axis=1, keepdims=True)
    cov = np.atleast_2d(np.cov(centered))
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    z = centered / std[:, None]
    n = z.shape[1]
    products = z @ z.T
    squared = z**2
    corr = products / (n - 1)
    var = (squared @ squared.T - n * (products / n) ** 2) * n / (n - 1) ** 3
    np.fill_diagonal(var, 0)
    np.fill_diagonal(corr, 0)
    intensity = np.clip(var.sum() / max((corr**2).sum(), 1e-12), 0, 1)
    result = (1 - intensity) * cov
    np.fill_diagonal(result, np.maximum(np.diag(cov), 2e-8))
    return result


def distribute(parents: np.ndarray, members: csr_array, allocation: np.ndarray) -> np.ndarray:
    """Divide each parent among its immediate children, splitting zero totals evenly."""
    denominator = members.T @ (members @ allocation)
    tiny = np.abs(denominator) < 1e-8
    counts = members.T @ members.sum(axis=1)
    weights = np.where(tiny, 1 / counts[:, None], allocation / np.where(tiny, 1, denominator))
    return weights * (members.T @ parents)


def project_forecasts(
    matrix: csr_array, leaves: np.ndarray, values: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Solve the weighted least-squares problem in terms of aggregate discrepancies."""
    from scipy.sparse import csr_array
    from scipy.sparse.linalg import splu

    size = values.shape[0]
    upper = np.setdiff1d(np.arange(size), leaves)
    if upper.size == 0:
        return values[leaves]

    def rows(indices: np.ndarray) -> csr_array:
        n = len(indices)
        return csr_array((np.ones(n), (np.arange(n), indices)), shape=(n, size))

    constraints = rows(upper) - matrix[upper, :] @ rows(leaves)
    discrepancies = constraints @ values
    corrections: np.ndarray
    if weights.ndim == 1:
        # Keep diagonal weight methods sparse, even with many bottom series.
        weighted = constraints.multiply(weights).tocsr()
        system = (weighted @ constraints.T).tocsc()
        corrections = splu(system).solve(discrepancies)
    else:
        weighted = constraints @ weights
        system = weighted @ constraints.T
        # Coherent residuals can cancel to rounding error. Discard these
        # directions even when every discrepancy has near-zero variance.
        tolerance = np.finfo(float).eps * size * np.abs(weights).max()
        system[np.abs(system) <= tolerance] = 0
        corrections = np.linalg.lstsq(system, discrepancies, rcond=None)[0]
    return values[leaves] - weighted[:, leaves].T @ corrections


def empirical_risk(
    matrix: csr_array,
    leaves: np.ndarray,
    values: np.ndarray,
    fitted: np.ndarray,
    actual: np.ndarray,
    *,
    lambda_reg: float,
    bottom_up: bool,
) -> np.ndarray:
    """Fit the map from all nodes to leaves by minimizing error at every level."""
    if lambda_reg == 0:
        # Apply pinv(S) @ actual @ pinv(fitted) to the future values without
        # constructing a dense leaf-by-node projection or normal equations.
        targets = project_forecasts(matrix, leaves, actual, np.ones(len(actual)))
        weights: np.ndarray = np.linalg.lstsq(fitted, values, rcond=None)[0]
        return targets @ weights

    from scipy.optimize import Bounds, minimize

    target = actual - matrix @ fitted[leaves] if bottom_up else actual
    predictors = values
    if np.all(fitted == fitted[:, :1]):
        # Constant predictors are collinear. Any adjustment can be made with
        # the smallest L1 penalty using only those of largest absolute value.
        magnitude = np.abs(fitted[:, 0])
        keep = magnitude == magnitude.max()
        fitted = fitted[keep]
        predictors = values[keep]

    # Rescale each predictor to unit norm, keeping the penalty in the
    # original coefficient units.
    scales = np.linalg.norm(fitted, axis=1)
    scales[scales == 0] = 1
    design = fitted / scales[:, None]
    penalty = lambda_reg * target.size / scales
    shape = (2, len(leaves), len(fitted))

    def objective(parts: np.ndarray) -> tuple[float, np.ndarray]:
        # Splitting coefficients into positive and negative parts makes the
        # L1 penalty linear. Apply the two factors of the design separately
        # to avoid materializing kron(matrix, design.T).
        positive, negative = parts.reshape(shape)
        error = matrix @ ((positive - negative) @ design) - target
        gradient = (matrix.T @ error) @ design.T
        loss = 0.5 * (error**2).sum() + ((positive + negative) * penalty).sum()
        return float(loss), np.stack((penalty + gradient, penalty - gradient)).ravel()

    if len(fitted) == 1:
        # With one unit-norm predictor, start at each leaf's least-squares
        # fit so the solver only needs to account for the penalty and totals.
        coefficients = target[leaves] @ design.T
        initial = np.stack((coefficients.clip(min=0), (-coefficients).clip(min=0)))
    else:
        initial = np.zeros(shape)
    solution = minimize(
        objective,
        initial.ravel(),
        method="L-BFGS-B",
        bounds=Bounds(0, np.inf),
        jac=True,
        options={"ftol": 1e-15, "gtol": 1e-10, "maxls": 50},
    )
    if not solution.success:
        message = f"Regularized ERM did not converge: {solution.message}"
        if solution.status != 1 or not np.isfinite(solution.fun):
            raise ValueError(message)
        warnings.warn(f"{message}. Using the last iterate.", RuntimeWarning, stacklevel=2)
    positive, negative = solution.x.reshape(shape)
    adjustment = ((positive - negative) / scales) @ predictors
    return adjustment + values[leaves] if bottom_up else adjustment
