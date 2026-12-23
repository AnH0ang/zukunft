"""Quantile losses and interval scores."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from attrs import field, frozen

from zukunft.frames import qname, quantiles

from .base import BaseDerivedMetric, Metric, custom, metric_fields
from .inputs import MetricInputs

_actual = pl.col("actual").cast(pl.Float64)


def pinball_loss(levels: tuple[float, ...]) -> pl.Expr:
    """Average each row’s asymmetric loss across the selected quantiles."""
    losses = []
    for q in levels:
        error = _actual - pl.col(qname(q))
        losses.append(pl.when(error >= 0).then(q * error).otherwise((q - 1) * error))
    return pl.mean_horizontal(losses)


def _levels(q: float | Sequence[float] | None) -> tuple[float, ...]:
    return quantiles([q] if isinstance(q, (int, float)) else q)


@frozen(field_transformer=metric_fields)
class Pinball(BaseDerivedMetric):
    """Score the requested quantiles or infer them from the forecast columns."""

    name: str = "pinball"
    q: tuple[float, ...] = field(default=None, converter=_levels)
    infer_quantiles: bool = field(init=False)

    @infer_quantiles.default
    def _infer_quantiles(self) -> bool:
        return not self.q

    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Average pinball loss over observations and quantile levels."""
        if self.infer_quantiles:
            if inputs is None:
                return pl.col("_zk_pinball").mean()
            return pinball_loss(inputs.levels(self.name)).mean()
        return pinball_loss(self.q).mean()


def pinball(q: float | Sequence[float] | None = None) -> Metric:
    """Average asymmetric absolute loss over the indicated quantiles or all present.

    Parameters
    ----------
    q
        One probability or a sequence of probabilities. Omit to use all quantile columns.

    Returns
    -------
    Metric
        A score named pinball to minimize.
    """
    return Pinball(q=q)


@frozen(field_transformer=metric_fields)
class CRPS(Pinball):
    """Approximate the continuous ranked probability score from forecast quantiles."""

    name: str = "crps"

    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Return twice the mean pinball loss."""
        return 2 * super().score(inputs)


def crps(q: Sequence[float] | None = None) -> Metric:
    """Approximate the continuous ranked probability score by twice mean pinball loss.

    Parameters
    ----------
    q
        Ordered quantile probabilities. Omit to use all available levels.

    Returns
    -------
    Metric
        A score named crps to minimize.
    """
    return CRPS(q=q)


def bounds(lo: float, hi: float) -> tuple[pl.Expr, pl.Expr]:
    """Validate the interval probabilities and return their forecast columns."""
    quantiles([lo, hi])
    if lo >= hi:
        raise ValueError("lower quantile must precede upper quantile")
    return pl.col(qname(lo)).cast(pl.Float64), pl.col(qname(hi)).cast(pl.Float64)


def coverage(lower: float, upper: float) -> Metric:
    """Share of observations inside an inclusive prediction interval.

    Parameters
    ----------
    lower
        Probability of the lower prediction quantile.
    upper
        Probability of the upper prediction quantile.

    Returns
    -------
    Metric
        A score named coverage to maximize.
    """
    low, high = bounds(lower, upper)
    return custom(_actual.is_between(low, high).mean().alias("coverage"), False)


def interval_width(lower: float, upper: float) -> Metric:
    """Mean prediction interval width in target units.

    Parameters
    ----------
    lower
        Probability of the lower prediction quantile.
    upper
        Probability of the upper prediction quantile.

    Returns
    -------
    Metric
        A score named interval_width to minimize at comparable coverage.
    """
    low, high = bounds(lower, upper)
    return custom((high - low).mean().alias("interval_width"))


def constraint_violation(lower: float, upper: float) -> Metric:
    """Mean distance to the interval, counting observations inside it as zero.

    Parameters
    ----------
    lower
        Probability of the lower prediction quantile.
    upper
        Probability of the upper prediction quantile.

    Returns
    -------
    Metric
        A score named constraint_violation to minimize.
    """
    low, high = bounds(lower, upper)
    distance = (low - _actual).clip(0) + (_actual - high).clip(0)
    return custom(distance.mean().alias("constraint_violation"))


def winkler(lower: float, upper: float) -> Metric:
    """Interval width plus asymmetric penalties for missed observations.

    Parameters
    ----------
    lower
        Probability of the lower prediction quantile.
    upper
        Probability of the upper prediction quantile.

    Returns
    -------
    Metric
        A score named winkler to minimize.
    """
    low, high = bounds(lower, upper)
    below = (low - _actual).clip(0) / lower
    above = (_actual - high).clip(0) / (1 - upper)
    return custom((high - low + below + above).mean().alias("winkler"))
