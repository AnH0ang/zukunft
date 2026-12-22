"""Model conditional variance with lagged squared innovations and variances."""

from __future__ import annotations

from attrs import Attribute, field, frozen

from .arch import ARCH


@frozen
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

    q: int = field(default=1)

    @q.validator
    def _validate_q(self, _: Attribute[int], value: int) -> None:
        if type(value) is not int or value < 0:
            raise ValueError("q requires a non-negative integer")
