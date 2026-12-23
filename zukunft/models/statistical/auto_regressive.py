"""Fit an autoregression using all lags up to an order or explicit lag indices."""

from __future__ import annotations

from attrs import Attribute, field, frozen

from .base import BaseRegression
from .kernels import Settings
from .parameters import Durations, Lengths, normalize_lengths, period_size, resolve_lengths


@frozen
class AutoRegressive(BaseRegression):
    """Fit an autoregression using all lags up to an order or explicit lag indices.

    Least squares estimates an intercept and coefficients for the selected
    target lags and any known regressors. Forecasts advance one step at a
    time, using earlier predictions when a lag falls beyond the training data.

    Parameters
    ----------
    lags
        Maximum lag or a sequence of individual lag lengths.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.
    known
        Names of numeric regressors available throughout the forecast horizon.

    Returns
    -------
    AutoRegressive
        An immutable model specification for a Forecaster.

    References
    ----------
    [G. U. Yule (1927). "On a Method of Investigating Periodicities in Disturbed
    Series, with Special Reference to Wolfer's Sunspot
    Numbers"](https://doi.org/10.1098/rsta.1927.0007).

    [Rob J. Hyndman and George Athanasopoulos (2021). "Forecasting: Principles
    and Practice", §9.3, Autoregressive models](https://otexts.com/fpp3/arima.html).
    """

    lags: Lengths = field(default=1, converter=normalize_lengths)

    @lags.validator
    def _validate_lags(self, _: Attribute[Lengths], lags: Lengths) -> None:
        if isinstance(lags, str):
            period_size(lags)
        elif isinstance(lags, int):
            if lags < 1:
                raise ValueError("lags must be positive")
        elif not lags or any(period_size(x) < 1 for x in lags) or len(lags) != len(set(lags)):
            raise ValueError("lags requires distinct positive integers")

    def durations(self, freq: str) -> Durations:
        """Resolve target lag durations at the panel frequency."""
        return {**super().durations(freq), "lags": resolve_lengths(self.lags, freq)}

    def settings(self) -> Settings:
        """Encode the requested autoregressive lags for the kernel."""
        args = super().settings()
        if isinstance(self.lags, int):
            args["lags"] = list(range(1, self.lags + 1))
        return args
