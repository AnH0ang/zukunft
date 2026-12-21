"""Model conditional variance with lagged squared innovations and variances."""

from __future__ import annotations

from dataclasses import dataclass

from .arch import ARCH


@dataclass(frozen=True)
class GARCH(ARCH):
    """Model conditional variance with lagged squared innovations and variances.

    Point forecasts are a simulated path, with an independent random stream
    restarted at seed 1 for each series. Following StatsForecast, each shock
    uses the conditional standard deviation and the native Gaussian interval
    uses the conditional variance as its multiplier.

    Parameters
    ----------
    p
        Number of past squared innovations in the variance recursion.
    q
        Number of past conditional variances in the recursion.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    GARCH
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.GARCH(p=1, q=1)
    """

    q: int = 1

    def __post_init__(self) -> None:
        """Check the GARCH order."""
        super().__post_init__()
        if type(self.q) is not int or self.q < 0:
            raise ValueError("q requires a non-negative integer")
