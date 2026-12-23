"""Aggregate intermittent demand into buckets before smoothing."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class ADIDA(Statistical):
    """Aggregate intermittent demand into buckets before smoothing.

    The rounded mean interval between demands determines the block size.
    The model sums demand in complete blocks ending at the cutoff and fits
    simple exponential smoothing to the totals. Dividing the forecast total
    by the block size gives the demand forecast for each future step.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    ADIDA
        An immutable model specification for a Forecaster.

    References
    ----------
    [Konstantinos Nikolopoulos et al. (2011). "An aggregate–disaggregate intermittent
    demand approach (ADIDA) to forecasting: an empirical proposition and
    analysis"](https://doi.org/10.1057/jors.2010.32).
    """
