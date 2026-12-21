"""Model conditional variance with lagged squared innovations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .base import Statistical


@dataclass(frozen=True)
class ARCH(Statistical):
    """Model conditional variance with lagged squared innovations.

    Point forecasts are a simulated path, with an independent random stream
    restarted at seed 1 for each series. Following StatsForecast, each shock
    uses the conditional standard deviation and the native Gaussian interval
    uses the conditional variance as its multiplier.

    Parameters
    ----------
    p
        Number of past squared innovations in the variance recursion.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    ARCH
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.ARCH(p=2)
    """

    p: int = 1

    def __post_init__(self) -> None:
        """Check the ARCH order."""
        super().__post_init__()
        if type(self.p) is not int or self.p < 1:
            raise ValueError("p requires a positive integer")

    def settings(self) -> dict[str, Any]:
        """Encode the ARCH and GARCH lag orders for the volatility kernel."""
        args = super().settings()
        args["order"] = [self.p, 0, args.get("q", 0)]
        return args
