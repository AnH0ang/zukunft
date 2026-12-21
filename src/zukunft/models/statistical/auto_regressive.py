"""Fit an autoregression using all lags up to an order or explicit lag indices."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ...panel import Length, steps
from .base import BaseRegression


@dataclass(frozen=True)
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

    lags: Length | Sequence[Length] = 1

    def __post_init__(self) -> None:
        """Validate the model settings and normalize sequences."""
        super().__post_init__()
        if isinstance(self.lags, str):
            steps(self.lags, self.lags)
        elif isinstance(self.lags, int):
            if self.lags < 1:
                raise ValueError("lags must be positive")
        else:
            values = tuple(self.lags)
            if (
                not values
                or any(steps(x, x if isinstance(x, str) else "1i") < 1 for x in values)
                or len(values) != len(set(values))
            ):
                raise ValueError("lags requires distinct positive integers")
            object.__setattr__(self, "lags", values)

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
