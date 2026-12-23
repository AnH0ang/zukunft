"""Average intermittent demand forecasts over multiple aggregation levels."""

from __future__ import annotations

from attrs import frozen

from .base import Statistical


@frozen
class IMAPA(Statistical):
    """Average intermittent demand forecasts over multiple aggregation levels.

    IMAPA sums demand in blocks of every size from one step through the
    rounded mean interval between demands. At each size it fits simple
    exponential smoothing to the totals and divides the forecast by the
    block size. The average of these forecasts gives the predicted demand
    per step.

    Parameters
    ----------
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    IMAPA
        An immutable model specification for a Forecaster.

    References
    ----------
    [Fotios Petropoulos and Nikolaos Kourentzes (2015). "Forecast combinations for
    intermittent demand"](https://doi.org/10.1057/jors.2014.62).

    [Nixtla. "IMAPA Model"](https://nixtlaverse.nixtla.io/statsforecast/docs/models/imapa.html).
    """
