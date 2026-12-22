"""Fit an autoregression using all lags up to an order or explicit lag indices."""

from __future__ import annotations

from attrs import Attribute, field, frozen

from .base import BaseRegression
from .kernels import Settings
from .parameters import Durations, Lengths, normalize_lengths, period_size, resolve_lengths


@frozen
class AutoRegressive(BaseRegression):
    """Fit an autoregression using all lags up to an order or explicit lag indices.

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

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.AutoRegressive(lags=[1, 7, 14])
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
