"""Return one fixed value, including null, for every step."""

from __future__ import annotations

from math import isfinite
from typing import TYPE_CHECKING

import polars as pl
from attrs import Attribute, field, frozen

from .base import Statistical

if TYPE_CHECKING:
    from zukunft.forecaster.engine import FittedModel
    from zukunft.uncertainty.sampling import PathSampler


@frozen
class Constant(Statistical):
    """Return one fixed value, including null, for every step.

    The supplied value sets the forecast level for every series. Fitting
    estimates no parameters, and each simulated path repeats the same forecast.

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

    References
    ----------
    [scikit-learn developers. "DummyRegressor", constant
    strategy](https://scikit-learn.org/stable/modules/generated/sklearn.dummy.DummyRegressor.html).
    """

    value: float | None = field(default=0.0)

    _supports_batch = True

    @value.validator
    def _validate_value(self, _: Attribute[float | None], value: float | None) -> None:
        if value is not None and not isfinite(value):
            raise ValueError("Constant requires a finite value or None")

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
        """Repeat the constant forecast for each requested sample."""
        samples = pl.int_range(sampler.n, dtype=pl.UInt32, eager=True).alias("sample")
        return base.join(samples.to_frame(), how="cross")
