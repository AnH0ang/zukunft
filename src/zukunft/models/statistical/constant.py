"""Return one fixed value, including null, for every step."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

import polars as pl

from .base import Statistical

if TYPE_CHECKING:
    from ...forecaster.engine import Leaf
    from ...forecaster.paths import PathSampler


@dataclass(frozen=True)
class Constant(Statistical):
    """Return one fixed value, including null, for every step.

    Parameters
    ----------
    value
        Number to return for each horizon step. Use None for null predictions.
    season
        Panel period. This nonseasonal model ignores the period.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    Constant
        An immutable model specification for a Forecaster.

    Examples
    --------
    >>> from zukunft import models
    >>> model = models.Constant(0.0)
    """

    value: float | None = 0.0

    _supports_batch = True

    def __post_init__(self) -> None:
        """Check the forecast value."""
        super().__post_init__()
        if self.value is not None and not isfinite(self.value):
            raise ValueError("Constant requires a finite value or None")

    def sample_paths(self, sampler: PathSampler, leaf: Leaf, base: pl.DataFrame) -> pl.DataFrame:
        """Repeat the constant forecast for each requested sample."""
        samples = pl.int_range(sampler.n, dtype=pl.UInt32, eager=True).alias("sample")
        return base.join(samples.to_frame(), how="cross")
