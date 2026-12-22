"""Forecast errors relative to seasonal differences or a benchmark model."""

from __future__ import annotations

import polars as pl
from attrs import field, frozen

from .base import BaseDerivedMetric, Metric, metric_fields
from .inputs import MetricInputs

_actual = pl.col("actual")
_error = _actual - pl.col("pred")


@frozen(field_transformer=metric_fields)
class MASE(BaseDerivedMetric):
    """Measure absolute errors relative to seasonal changes in the training data."""

    name: str = "mase"
    season: int | str = 1

    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Average absolute errors divided by the mean absolute seasonal change."""
        scale = inputs.scale(self.name, self.season, pl.Expr.abs) if inputs else pl.col("scale")
        return (_error.abs() / scale.replace(0, None)).mean()


def mase(season: int | str = 1) -> Metric:
    """Mean absolute error scaled by historical seasonal differences.

    Parameters
    ----------
    season
        Lag used to compute the mean absolute seasonal change from the panel.

    Returns
    -------
    Metric
        A score named mase to minimize. Pass panel to evaluate to supply the historical scale.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.], "scale": [2., 2.]})
    >>> data.select(mase(season=7).expr).item()
    0.5
    """
    return MASE(season=season)


@frozen(field_transformer=metric_fields)
class RMSSE(BaseDerivedMetric):
    """Measure squared errors relative to seasonal changes in the training data."""

    name: str = "rmsse"
    season: int | str = 1

    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Take the square root after averaging the scaled squared errors."""
        scale = (
            inputs.scale(self.name, self.season, lambda d: d.pow(2)) if inputs else pl.col("scale")
        )
        return (_error.pow(2) / scale.replace(0, None)).mean().sqrt()


def rmsse(season: int | str = 1) -> Metric:
    """Root mean squared error relative to seasonal naive squared error.

    Parameters
    ----------
    season
        Lag used to compute the mean squared seasonal change from the panel.

    Returns
    -------
    Metric
        A score named rmsse to minimize. Pass panel to evaluate to supply the historical scale.

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "pred": [3., 3.], "scale": [4., 4.]})
    >>> data.select(rmsse(season=7).expr).item()
    0.5
    """
    return RMSSE(season=season)


@frozen(field_transformer=metric_fields)
class Skill(BaseDerivedMetric):
    """Measure improvement in mean absolute error over a reference model."""

    name: str = "skill"
    lower_is_better: bool = False
    vs: str = field(kw_only=True)

    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Subtract the ratio of model and benchmark errors from one."""
        benchmark = inputs.benchmark(self.vs) if inputs else pl.col("_benchmark")
        return 1 - _error.abs().mean() / (_actual - benchmark).abs().mean().replace(0, None)


def skill(vs: str) -> Metric:
    """Proportional improvement in MAE relative to a named model.

    Parameters
    ----------
    vs
        Name of the reference forecast in the model column.

    Returns
    -------
    Metric
        One minus the ratio of model MAE to benchmark MAE. Higher values win.

    Examples
    --------
    >>> import zukunft as zk
    >>> data = pl.DataFrame({"t": [1, 1], "actual": [1., 1.],
    ...                      "pred": [3., 2.], "model": ["last", "test"]})
    >>> zk.evaluate(data, skill(vs="last")).sort("model")["skill"].to_list()
    [0.0, 0.5]
    """
    return Skill(vs=vs)
