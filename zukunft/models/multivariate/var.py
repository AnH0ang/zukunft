"""Ordinary least squares and lag selection for vector autoregressions."""

from __future__ import annotations

from collections.abc import Sequence
from math import log

import numpy as np
from attrs import field, frozen, validators

from zukunft.panel import Panel

from .alignment import aligned
from .base import FittedSystem, Multivariate, lag_matrix

_TRENDS = {"n": 0, "c": 1, "ct": 2, "ctt": 3}


def _criterion(ic: str, x: np.ndarray, y: np.ndarray) -> float:
    n, d = x.shape
    k = y.shape[1]
    errors: np.ndarray = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
    sign, logdet = np.linalg.slogdet(errors.T @ errors / n)
    if sign <= 0:
        raise ValueError("Lag selection requires a nonsingular residual covariance")
    if ic == "fpe":
        return float(logdet) + k * log((n + d) / (n - d))
    penalty = {"aic": 2, "bic": log(n), "hqic": 2 * log(log(n))}
    return float(logdet) + penalty[ic] * k * d / n


@frozen
class VAR(Multivariate):
    """Forecast aligned series jointly with a vector autoregression.

    Least squares fits one equation per series using lags of every target
    and any shared regressors. At each forecast step, the predictions for
    all series become inputs for later steps. Fit on stationary levels or
    use a difference transform with bootstrap or conformal intervals.

    Parameters
    ----------
    lags
        Number of lags, or the largest candidate when selecting by a criterion.
    trend
        Use no deterministic term ("n"), an intercept ("c"), or an intercept
        with a linear ("ct") or quadratic ("ctt") time trend.
    ic
        Choose the order by AIC, BIC, HQIC or final prediction error ("fpe").
        Candidates share the same training dates. The selected order is then
        refitted on all eligible dates. The default fits the specified order.
    known
        Numeric regressors shared by all series and known through the horizon.
    transforms
        Transformations applied before estimation and inverted after forecasting.

    Returns
    -------
    VAR
        A joint model specification for a Forecaster.

    References
    ----------
    [Christopher A. Sims (1980). "Macroeconomics and Reality"](https://doi.org/10.2307/1912017).
    """

    lags: int = 1
    trend: str = field(default="c", kw_only=True, validator=validators.in_(_TRENDS))
    ic: str | None = field(
        default=None, kw_only=True, validator=validators.in_((None, "aic", "bic", "hqic", "fpe"))
    )

    def __attrs_post_init__(self) -> None:
        """Check the order and exclude empty equations."""
        if type(self.lags) is not int or self.lags < 0:
            raise ValueError("lags must be a nonnegative integer")
        if not self.lags and self.trend == "n" and not self.known:
            raise ValueError("VAR with zero lags needs a deterministic term or known regressors")

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> FittedSystem:
        """Estimate all equations by least squares, optionally selecting the lag order."""
        data = aligned(panel, self.known)
        p, k = self.lags, len(data.keys)
        deterministic = np.vander(
            np.arange(1, len(data.y) + 1, dtype=float), _TRENDS[self.trend], increasing=True
        )
        exog = np.column_stack((deterministic, data.x))
        d = exog.shape[1]
        rows = data.rows(p)
        if len(rows) - (p * k + d) < (k if self.ic else 1):
            raise ValueError("Too few complete observations for VAR, reduce lags or series count")
        if self.ic:
            # Compare nested regressions on a common sample before the final refit.
            design = np.column_stack((exog[rows], lag_matrix(data.y, rows, p)))
            scores = {
                order: _criterion(self.ic, design[:, : d + order * k], data.y[rows])
                for order in range(0 if d else 1, p + 1)
            }
            p = min(scores, key=scores.__getitem__)
            rows = data.rows(p)

        x = np.column_stack((exog[rows], lag_matrix(data.y, rows, p)))
        y = data.y[rows]
        coef: np.ndarray = np.linalg.lstsq(x, y, rcond=None)[0]
        return self._fitted(
            data, rows, coef[d:].reshape(p, k, k), coef[:d], y - x @ coef, len(y) - x.shape[1]
        )
