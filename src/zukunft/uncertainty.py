"""Interval and sample-path configuration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ._utils import Names, Spec, names, quantiles

__all__ = ["native", "conformal", "bootstrap", "quantile_regression"]


def interval(*widths: float) -> list[float]:
    """Convert central interval probabilities to sorted quantile levels.

    Parameters
    ----------
    *widths
        Central probability widths, strictly between zero and one.

    Returns
    -------
    list of float
        Lower and upper probabilities sorted in ascending order.

    Examples
    --------
    >>> interval(0.8, 0.95)
    [0.025, 0.1, 0.9, 0.975]
    """
    return list(quantiles([(1 + s * w) / 2 for w in widths for s in (-1, 1)]))


@dataclass(frozen=True)
class Uncertainty(Spec):
    """Specify how to estimate forecast intervals.

    Parameters
    ----------
    kind
        Name of the interval method.
    cv
        Inner validation schedule or number of expanding folds.
    by
        Columns defining independent calibration pools.
    method
        Conformal score treatment, either 'distribution' or 'error'.
    transfer
        Allow an unseen group to borrow the broader model and step pool.
    n
        Number of simulated paths.
    seed
        Random seed for path generation.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> Uncertainty("native").kind
    'native'
    """

    kind: str
    cv: Any = None
    by: tuple[str, ...] = ()
    method: str = "distribution"
    transfer: Any = None
    n: int = 500
    seed: int = 0


def native() -> Uncertainty:
    """Ask each fitted model for its own quantiles.

    Parameters
    ----------
    None

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> native().kind
    'native'
    """
    return Uncertainty("native")


def quantile_regression() -> Uncertainty:
    """Train a separate direct estimator for each quantile.

    Parameters
    ----------
    None

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> quantile_regression().kind
    'quantile_regression'
    """
    return Uncertainty("quantile_regression")


def conformal(
    cv: Any = 4, method: str = "distribution", by: Names = None, transfer: Any = None
) -> Uncertainty:
    """Calibrate per-step intervals using inner backtest residuals.

    Parameters
    ----------
    cv
        Inner split or number of expanding validation folds.
    method
        Use distribution for quantiles of symmetric forecast paths or error
        for intervals whose radii are quantiles of absolute errors.
    by
        Additional columns defining which series share a calibration pool.
    transfer
        If true, use pooled scores for groups missing from calibration.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> conformal(cv=5, by="region").by
    ('region',)
    """
    if method not in ("distribution", "error"):
        raise ValueError("conformal method must be 'distribution' or 'error'")
    return Uncertainty("conformal", cv, tuple(names(by)), method, transfer)


def bootstrap(n: int = 500, seed: int = 0) -> Uncertainty:
    """Estimate forecast quantiles from n simulated paths.

    Parameters
    ----------
    n
        Number of simulated paths.
    seed
        Random seed for reproducible simulations.

    Returns
    -------
    Uncertainty
        An interval method for a forecaster.

    Examples
    --------
    >>> bootstrap(n=100, seed=7).n
    100
    """
    if n < 1:
        raise ValueError("bootstrap requires n >= 1")
    return Uncertainty("bootstrap", n=n, seed=seed)
