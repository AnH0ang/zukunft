"""Subset autoregression with adaptive memory shortening."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from attrs import field, frozen, validators

from zukunft import _kernels
from zukunft.models.capabilities import Capabilities
from zukunft.models.statespace.base import intervals
from zukunft.models.window import Window, WindowModel


@frozen(eq=False)
class _ARARFit:
    history: list[float]
    coefficients: list[float]
    intercept: float
    sigma: float
    fitted: list[float]

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Propagate the estimated filter and its innovation variance."""
        mean, scale = _kernels.arar_predict(
            self.history, self.coefficients, self.intercept, self.sigma, len(dates)
        )
        return intervals(np.asarray(mean), np.asarray(scale), quantiles)

    def insample(self) -> np.ndarray:
        """Return one-step predictions after the combined filter's initial lags."""
        return np.asarray(self.fitted)


@frozen
class ARAR(WindowModel):
    """Shorten the series memory and select a four-lag autoregression.

    ARAR filters out persistent dependence, then fits autoregressions to
    the centered, filtered series. It keeps lag one and the three other lags
    that together minimize the estimated innovation variance. Combining the
    filters gives a recursion for forecasts on the original scale.

    Parameters
    ----------
    max_ar_depth
        Largest candidate autoregressive lag. The default uses 26 for more
        than 40 observations and at most 13 for shorter series.
    max_lag
        Upper limit on the autocovariance lags available to the search.
        The default follows the training length.
    safe
        Fall back to the historical mean when there are fewer than five
        observations, the lag limits are incompatible or estimation fails.
    transforms
        Reversible target transforms.

    Returns
    -------
    ARAR
        An immutable model specification with Gaussian forecast intervals.

    References
    ----------
    [Peter J. Brockwell et al. (1991). "ARAR"](https://doi.org/10.1007/978-1-4612-3116-5_7).
    """

    max_ar_depth: int | None = None
    max_lag: int | None = None
    safe: bool = field(default=True, validator=validators.instance_of(bool))

    @property
    def capabilities(self) -> Capabilities:
        """Require only the target history."""
        return super().capabilities.replace(known=False)

    def __attrs_post_init__(self) -> None:
        """Check lag types before the length-dependent defaults are resolved."""
        if self.known:
            raise ValueError("ARAR does not support known regressors")
        for value in (self.max_ar_depth, self.max_lag):
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError("ARAR lag limits require positive integers")

    def fit_window(self, window: Window, h: int) -> _ARARFit:
        """Estimate the combined filter on the observed target."""
        history = window.y.tolist()
        return _ARARFit(
            history, *_kernels.arar_fit(history, self.max_ar_depth, self.max_lag, self.safe)
        )
