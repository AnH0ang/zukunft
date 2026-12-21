"""Quantile losses and interval scores."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import polars as pl

from ..base.frames import qname, quantiles
from .base import BaseDerivedMetric, Metric, custom
from .inputs import MetricInputs

_actual = pl.col("actual")


def pinball_loss(levels: tuple[float, ...]) -> pl.Expr:
    """Average each row’s asymmetric loss across the selected quantiles."""
    losses = []
    for q in levels:
        error = _actual - pl.col(qname(q))
        losses.append(pl.when(error >= 0).then(q * error).otherwise((q - 1) * error))
    return pl.mean_horizontal(losses)


@dataclass(frozen=True)
class Pinball(BaseDerivedMetric):
    """Score the requested quantiles or infer them from the forecast columns."""

    name: str = "pinball"
    infer_quantiles: bool = field(init=False)
    q: float | Sequence[float] | None = None

    def __post_init__(self) -> None:
        """Normalize explicit probabilities and record whether to infer them."""
        levels = quantiles([self.q] if isinstance(self.q, (int, float)) else self.q)
        object.__setattr__(self, "q", levels)
        object.__setattr__(self, "infer_quantiles", not levels)
        super().__post_init__()

    def score(self, inputs: MetricInputs | None) -> pl.Expr:
        """Average pinball loss over observations and quantile levels."""
        if self.infer_quantiles:
            if inputs is None:
                return pl.col("_zk_pinball").mean()
            return pinball_loss(inputs.levels(self.name)).mean()
        assert isinstance(self.q, tuple)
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

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.5": [3., 3.]})
    >>> data.select(pinball(0.5).expr).item()
    0.5
    """
    return Pinball(q=q)


@dataclass(frozen=True)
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

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.5": [3., 3.]})
    >>> data.select(crps([0.5]).expr).item()
    1.0
    """
    return CRPS(q=q)


def bounds(lo: float, hi: float) -> tuple[pl.Expr, pl.Expr]:
    """Validate the interval probabilities and return their forecast columns."""
    quantiles([lo, hi])
    if lo >= hi:
        raise ValueError("lower quantile must precede upper quantile")
    return pl.col(qname(lo)), pl.col(qname(hi))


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

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.1": [2., 2.], "q0.9": [4., 4.]})
    >>> data.select(coverage(0.1, 0.9).expr).item()
    1.0
    """
    low, high = bounds(lower, upper)
    return custom(_actual.is_between(low, high).mean().alias("coverage"), False)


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

    Examples
    --------
    >>> data = pl.DataFrame({"actual": [2., 4.], "q0.1": [2., 2.], "q0.9": [4., 4.]})
    >>> data.select(winkler(0.1, 0.9).expr).item()
    2.0
    """
    low, high = bounds(lower, upper)
    below = (low - _actual).clip(0) / lower
    above = (_actual - high).clip(0) / (1 - upper)
    return custom((high - low + below + above).mean().alias("winkler"))
