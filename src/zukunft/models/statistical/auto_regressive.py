"""Fit an autoregression using all lags up to an order or explicit lag indices."""

from __future__ import annotations

from typing import Any

from attrs import Attribute, field, frozen

from ...panel import steps
from .base import BaseRegression, Lengths, normalize_lengths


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
    def _validate_lags(self, _: Attribute, lags: Lengths) -> None:
        if isinstance(lags, str):
            steps(lags, lags)
        elif isinstance(lags, int):
            if lags < 1:
                raise ValueError("lags must be positive")
        elif (
            not lags
            or any(steps(x, x if isinstance(x, str) else "1i") < 1 for x in lags)
            or len(lags) != len(set(lags))
        ):
            raise ValueError("lags requires distinct positive integers")

    def durations(self, freq: str) -> dict[str, Any]:
        """Resolve target lag durations at the panel frequency."""
        changes = super().durations(freq)
        if isinstance(self.lags, (str, int)):
            changes["lags"] = steps(self.lags, freq)
        else:
            changes["lags"] = tuple(steps(k, freq) for k in self.lags)
        return changes

    def settings(self) -> dict[str, Any]:
        """Encode the requested autoregressive lags for the kernel."""
        args = super().settings()
        if isinstance(self.lags, int):
            args["lags"] = list(range(1, self.lags + 1))
        return args
