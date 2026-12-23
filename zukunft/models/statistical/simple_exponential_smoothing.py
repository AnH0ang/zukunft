"""Exponential smoothing with fixed or least-squares estimated alpha."""

from __future__ import annotations

from attrs import field, frozen

from .base import Statistical
from .parameters import smoothing_weight


@frozen
class SimpleExponentialSmoothing(Statistical):
    """Estimate a changing level with simple exponential smoothing.

    The first observation initializes the level. Each new observation
    moves the level by `alpha` times the one-step forecast error, giving
    older observations exponentially less weight. The final level is the
    point forecast for every future step.

    Parameters
    ----------
    alpha
        Smoothing weight. None estimates it by minimizing squared error.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    SimpleExponentialSmoothing
        An immutable model specification for a Forecaster.

    References
    ----------
    [Robert G. Brown (1956). "Exponential Smoothing for Predicting
    Demand"](https://www.industrydocuments.ucsf.edu/tid/dae94e00).

    [Rob J. Hyndman and George Athanasopoulos (2021). "Forecasting: Principles and Practice",
    §8.1, Simple exponential smoothing](https://otexts.com/fpp3/exponential-smoothing.html).
    """

    alpha: float | None = field(default=None, validator=smoothing_weight)

    _supports_batch = True
