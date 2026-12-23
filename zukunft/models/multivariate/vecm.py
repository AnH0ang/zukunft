"""Reduced-rank estimation for cointegrated vector processes."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from attrs import field, frozen, validators

from zukunft.panel import Panel

from .alignment import aligned
from .base import FittedSystem, Multivariate, lag_matrix

_TERMS = ("n", "ci", "co", "li", "lo", "cili", "cilo", "coli", "colo")


def _cointegration(y: np.ndarray, levels: np.ndarray, x: np.ndarray, rank: int) -> np.ndarray:
    """Estimate the cointegrating space from partial canonical correlations."""
    if not rank:
        return np.empty((levels.shape[1], 0))
    # Project both differences and lagged levels off short-run regressors.
    joint = np.column_stack((y, levels))
    residuals: np.ndarray = joint - x @ np.linalg.lstsq(x, joint, rcond=None)[0]
    if np.linalg.matrix_rank(residuals) < residuals.shape[1]:
        raise ValueError("VECM requires linearly independent series and regressors")
    changes, lagged = np.split(residuals, [y.shape[1]], axis=1)
    a, _ = np.linalg.qr(changes)
    b, r = np.linalg.qr(lagged)
    directions = np.linalg.svd(b.T @ a, full_matrices=False)[0]
    return np.linalg.solve(r, directions[:, :rank])


@frozen
class VECM(Multivariate):
    """Forecast cointegrated series with a vector error correction model.

    Supply the original levels of all series. Reduced-rank regression
    identifies long-run relationships between their levels. Deviations
    from these relationships and recent changes across all series help
    predict the next change in each series. The fitted system produces
    forecasts in levels through an equivalent vector autoregression.

    Parameters
    ----------
    diff_lags
        Number of lags of the first differences, one less than the order in levels.
    rank
        Number of cointegrating relations, from zero to the series count.
    deterministic
        Use "n" for no deterministic terms. Include a constant ("ci" or "co")
        or a linear trend ("li" or "lo") inside or outside the cointegrating
        relations. Combine terms in that order, for example "coli".
    known
        Numeric regressors shared by all series and known through the horizon.
        They enter the short-run equations outside the cointegrating relations.
    transforms
        Transformations applied before estimation and inverted after forecasting.

    Returns
    -------
    VECM
        A joint model specification for a Forecaster.

    References
    ----------
    [Søren Johansen (1991). "Estimation and Hypothesis Testing of Cointegration
    Vectors in Gaussian Vector Autoregressive Models"](https://doi.org/10.2307/2938278).
    """

    diff_lags: int = 1
    rank: int = 1
    deterministic: str = field(default="n", kw_only=True, validator=validators.in_(_TERMS))

    def __attrs_post_init__(self) -> None:
        """Check the order and rank before fitting."""
        for name, value in (("diff_lags", self.diff_lags), ("rank", self.rank)):
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> FittedSystem:
        """Estimate the cointegrating space and convert the result to a VAR in levels."""
        data = aligned(panel, self.known)
        p, k = self.diff_lags + 1, len(data.keys)
        if self.rank > k:
            raise ValueError("VECM rank cannot exceed the number of series")
        rows = data.rows(p)
        inside = [i for i, term in enumerate(("ci", "li")) if term in self.deterministic]
        outside = [i for i, term in enumerate(("co", "lo")) if term in self.deterministic]
        d = self.diff_lags * k
        required = d + len(outside) + len(self.known) + k
        if self.rank:
            required += k + len(inside)
        if len(rows) < required:
            raise ValueError(
                "Too few complete observations for VECM, reduce diff_lags or series count"
            )

        diff = np.diff(data.y, axis=0)
        y = diff[rows - 1]
        lagged = lag_matrix(diff, rows - 1, self.diff_lags)
        trend = np.column_stack((np.ones(len(rows)), rows + 1))
        levels = np.column_stack((data.y[rows - 1], (trend - [0, 1])[:, inside]))
        x = np.column_stack((lagged, trend[:, outside], data.x[rows]))
        beta = _cointegration(y, levels, x, self.rank)
        design = np.column_stack((levels @ beta, x))
        coef: np.ndarray = np.linalg.lstsq(design, y, rcond=None)[0]
        long_run = beta @ coef[: self.rank]
        short_run = coef[self.rank :]

        # A coefficient on a first difference contributes to two adjacent level lags.
        weights = np.zeros((p, k, k))
        weights[0] = np.eye(k) + long_run[:k]
        changes = short_run[:d].reshape(self.diff_lags, k, k)
        weights[:-1] += changes
        weights[1:] -= changes
        effects = np.zeros((2, k))
        effects[inside] = long_run[k:]
        effects[outside] = short_run[d : d + len(outside)]
        if "li" in self.deterministic:
            effects[0] -= effects[1]  # The restricted trend is evaluated at t - 1.
        effects = np.vstack((effects, short_run[d + len(outside) :]))
        return self._fitted(data, rows, weights, effects, y - design @ coef, len(y))
