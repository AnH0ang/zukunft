"""Quantile requests and the default point forecast strategy."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Self

import polars as pl
from attrs import evolve, frozen

from zukunft.frames import quantiles

if TYPE_CHECKING:
    from zukunft.forecaster import Fitted
    from zukunft.models.dispatch import Trainable
    from zukunft.panel import Panel


def interval(*widths: float) -> list[float]:
    """Convert central interval probabilities to sorted quantile levels.

    Parameters
    ----------
    *widths
        Central probability widths, strictly between zero and one.

    Returns
    -------
    list of float
        Lower and upper probabilities sorted in ascending order.

    Examples
    --------
    >>> interval(0.8, 0.95)
    [0.025, 0.1, 0.9, 0.975]
    """
    return list(quantiles([(1 + s * w) / 2 for w in widths for s in (-1, 1)]))


@frozen(kw_only=True)
class Uncertainty:
    """Common behavior for interval strategies and point-only validation runs."""

    kind: ClassVar[str] = "_point"
    _native: ClassVar[bool] = False
    _model_intervals: ClassVar[bool] = False
    _path_intervals: ClassVar[bool] = False
    n: int = 500
    seed: int = 0

    def replace(self, **changes: object) -> Self:
        """Return the same interval strategy with updated settings."""
        return evolve(self, **changes)

    def check_model(self, name: str, model: Trainable) -> None:
        """Validate model requirements that are independent of the panel."""

    def check_fit(self, q: tuple[float, ...]) -> None:
        """Validate quantiles that have to be fixed before fitting."""

    def check_request(self, fitted: Fitted, h: int, q: tuple[float, ...]) -> None:
        """Validate prediction options against the fitted procedure."""

    def model_quantiles(self, q: tuple[float, ...]) -> tuple[float, ...]:
        """Pass levels to the model only when it estimates the quantiles."""
        return q if self._model_intervals else ()

    def intervals(
        self, f: Fitted, p: Panel, pred: pl.DataFrame, q: Sequence[float]
    ) -> pl.DataFrame:
        """Keep the model output unchanged unless calibration adds intervals."""
        return pred


def point_only() -> Uncertainty:
    """Skip interval estimation in inner backtests."""
    return Uncertainty()
