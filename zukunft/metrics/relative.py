"""Forecast errors relative to seasonal differences or a benchmark model."""

from __future__ import annotations

from typing import ClassVar

import polars as pl
from attrs import field, frozen

from .base import BaseDerivedMetric, Metric, metric_fields
from .inputs import MetricInputs

_actual = pl.col("actual").cast(pl.Float64)
_error = _actual - pl.col("pred")


def _square(value: pl.Expr) -> pl.Expr:
    return value.pow(2)


@frozen(field_transformer=metric_fields)
class ScaledError(BaseDerivedMetric):
    """Scale each error by the corresponding seasonal error through the cutoff."""

    season: int | str = 1
    median: ClassVar[bool] = False
    squared: ClassVar[bool] = False
    root: ClassVar[bool] = False

    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Use the same reduction for the historical scale and the scaled errors."""
        error = _square if self.squared else pl.Expr.abs
        aggregate = pl.Expr.median if self.median else pl.Expr.mean
        scale = (
            inputs.scale(self.name, self.season, error, aggregate) if inputs else pl.col("scale")
        )
        value = aggregate(error(_error) / scale.replace(0, None))
        return value.sqrt() if self.root else value


@frozen(field_transformer=metric_fields)
class MASE(ScaledError):
    """Measure absolute errors relative to seasonal changes in the training data."""

    name: str = "mase"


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
    """
    return MASE(season=season)


@frozen(field_transformer=metric_fields)
class MdASE(ScaledError):
    """Scale by the median absolute seasonal change."""

    name: str = "mdase"
    median = True


def mdase(season: int | str = 1) -> Metric:
    """Median absolute error scaled by the median absolute seasonal change.

    Parameters
    ----------
    season
        Historical lag. Rows with a zero scale are excluded.

    Returns
    -------
    Metric
        A score named mdase to minimize. Supply panel to evaluate.
    """
    return MdASE(season=season)


@frozen(field_transformer=metric_fields)
class MSSE(ScaledError):
    """Measure squared errors relative to seasonal changes in the training data."""

    name: str = "msse"
    squared = True


def msse(season: int | str = 1) -> Metric:
    """Mean squared error scaled by the mean squared seasonal change.

    Parameters
    ----------
    season
        Historical lag. Rows with a zero scale are excluded.

    Returns
    -------
    Metric
        A score named msse to minimize. Supply panel to evaluate.
    """
    return MSSE(season=season)


@frozen(field_transformer=metric_fields)
class RMSSE(MSSE):
    """Take the square root after averaging the scaled squared errors."""

    name: str = "rmsse"
    root = True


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
    """
    return RMSSE(season=season)


@frozen(field_transformer=metric_fields)
class MdSSE(MSSE):
    """Scale by the median squared seasonal change."""

    name: str = "mdsse"
    median = True


def mdsse(season: int | str = 1) -> Metric:
    """Median squared error scaled by the median squared seasonal change.

    Parameters
    ----------
    season
        Historical lag. Rows with a zero scale are excluded.

    Returns
    -------
    Metric
        A score named mdsse to minimize. Supply panel to evaluate.
    """
    return MdSSE(season=season)


@frozen(field_transformer=metric_fields)
class RMdSSE(MdSSE):
    """Take the square root after computing the median scaled squared error."""

    name: str = "rmdsse"
    root = True


def rmdsse(season: int | str = 1) -> Metric:
    """Root median squared error relative to median squared seasonal changes.

    Parameters
    ----------
    season
        Historical lag. Rows with a zero scale are excluded.

    Returns
    -------
    Metric
        A score named rmdsse to minimize. Supply panel to evaluate.
    """
    return RMdSSE(season=season)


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
    """
    return Skill(vs=vs)
