"""Model conditional variance with lagged squared innovations."""

from __future__ import annotations

from attrs import field, frozen

from .base import Statistical
from .kernels import Settings
from .parameters import positive_integer


@frozen
class ARCH(Statistical):
    """Model conditional variance with lagged squared innovations.

    ARCH estimates a baseline variance and weights for the last `p` squared
    shocks by maximizing the conditional Gaussian likelihood. A large shock
    raises the forecast variance until it leaves the lag window.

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

    References
    ----------
    [Robert F. Engle (1982). "Autoregressive Conditional Heteroscedasticity with Estimates
    of the Variance of United Kingdom Inflation"](https://doi.org/10.2307/1912773).
    """

    p: int = field(default=1, validator=positive_integer)

    def settings(self) -> Settings:
        """Encode the ARCH and GARCH lag orders for the volatility kernel."""
        args = super().settings()
        args["order"] = [self.p, 0, getattr(self, "q", 0)]
        return args
