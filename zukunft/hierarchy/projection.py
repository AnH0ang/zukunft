"""Numerical routines for allocating forecasts and projecting aggregate discrepancies."""

from __future__ import annotations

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
        try:
            corrections = np.linalg.solve(system, discrepancies)
        except np.linalg.LinAlgError:
            corrections = np.linalg.lstsq(system, discrepancies, rcond=None)[0]
    return values[leaves] - weighted[:, leaves].T @ corrections
