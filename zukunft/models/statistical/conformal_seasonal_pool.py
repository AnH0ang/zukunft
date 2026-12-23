"""Seasonal forecasts with a mixture of historical values and signed errors."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from math import ceil, floor, isfinite
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from attrs import Attribute, field, frozen, validators

from zukunft.frames import qname
from zukunft.frames import quantiles as normalize_quantiles
from zukunft.frames.batches import history, restrict
from zukunft.transforms import apply_transforms, invert_transforms

from .base import Statistical
from .parameters import positive_integer

if TYPE_CHECKING:
    from zukunft.forecaster.engine import FittedModel
    from zukunft.uncertainty.sampling import PathSampler


def _groups(
    state: pl.DataFrame, grid: pl.DataFrame, keys: Sequence[str], time: str
) -> Iterator[tuple[pl.DataFrame, np.ndarray]]:
    ordered = grid.sort(*keys, time)
    aligned = (
        ordered.select(keys)
        .unique(maintain_order=True)
        .join(
            state.select(*keys, "__history"),
            on=keys,
            how="left",
            nulls_equal=True,
            maintain_order="left",
        )
    )
    if aligned["__history"].null_count():
        raise ValueError("no fitted state for series")
    for part, values in zip(ordered.partition_by(keys), aligned["__history"], strict=True):
        yield part, np.asarray(values, dtype=float)


def _quantile(sorted_draws: np.ndarray, q: float) -> np.ndarray:
    n = len(sorted_draws)
    if q == 0.5:
        return sorted_draws[(n - 1) // 2 : n // 2 + 1].mean(axis=0)
    # Round outwards on a one-based scale and clip to the available observations.
    position = round((n + 1) * q, 8)
    rank = floor(position) if q < 0.5 else ceil(position)
    return sorted_draws[min(n, max(1, rank)) - 1]


@frozen
class ConformalSeasonalPool(Statistical):
    """Repeat the last season and estimate intervals from two empirical pools.

    For each draw, the model either samples a past value at the same seasonal
    position, favoring recent observations, or adds a recent signed seasonal
    error to the point forecast. An unseen position uses the latest observation.
    The mixture affects the interval bounds, which use finite-sample order
    statistics. The point forecast stays fixed.

    Parameters
    ----------
    season
        Cycle length in steps or a duration that divides into whole steps.
    n_samples
        Number of draws for native quantiles. Larger samples resolve more
        extreme tails.
    variant
        ``"fixed"`` gives both pools equal weight. ``"adaptive"`` reduces
        the seasonal weight to 0.3 for fewer than three observations in a
        position and to zero for a nonseasonal series. An empty error pool
        gives all weight to the seasonal observations.
    calib_frac
        Fraction of recent history used to collect seasonal errors, from
        zero to one.
    decay
        Non-negative exponential decay per step for historical values.
    seed
        Non-negative random seed for native quantiles. Pass a seed to
        `Fitted.sample` separately to control simulated paths.
    transforms
        Stages applied to the history before fitting.

    Returns
    -------
    ConformalSeasonalPool
        An immutable model specification for a Forecaster.

    References
    ----------
    [Valery Manokhin (2026). "Training-Free Probabilistic Time-Series Forecasting
    with Conformal Seasonal Pools"](https://arxiv.org/abs/2605.03789).
    """

    n_samples: int = field(default=100, validator=positive_integer)
    variant: str = field(default="adaptive", validator=validators.in_(("adaptive", "fixed")))
    calib_frac: float = field(default=0.5)
    decay: float = field(default=0.01)
    seed: int = field(default=0)

    _components = True
    _parametric_errors = False

    @calib_frac.validator
    def _validate_fraction(self, _: Attribute[float], value: float) -> None:
        if not 0 <= value <= 1:
            raise ValueError("calib_frac must be between zero and one")

    @decay.validator
    def _validate_decay(self, _: Attribute[float], value: float) -> None:
        if not isfinite(value) or value < 0:
            raise ValueError("decay must be finite and non-negative")

    @seed.validator
    def _validate_seed(self, _: Attribute[int], value: int) -> None:
        if type(value) is not int or value < 0:
            raise ValueError("seed must be a non-negative integer")

    @property
    def _period(self) -> int:
        if not isinstance(self.season, int):
            raise ValueError("bind the season to a panel frequency first")
        return self.season

    def fit_state(
        self,
        history: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        target: str,
        state: pl.DataFrame | None,
    ) -> pl.DataFrame:
        """Store ordered histories and one-step seasonal predictions."""
        y = pl.col(target).cast(pl.Float64)
        if not history.height or not history.select(y.is_finite().fill_null(False).all()).item():
            raise ValueError("ConformalSeasonalPool requires a nonempty finite target")
        return (
            history.sort(*keys, time)
            .group_by(keys, maintain_order=True)
            .agg(
                pl.lit(type(self).__name__).alias("selected"),
                y.alias("__history"),
                y.shift(self._period).alias("fitted"),
            )
        )

    def _draw(self, y: np.ndarray, uniform: np.ndarray) -> np.ndarray:
        # Each phase has its own empirical distribution, shared across cycles.
        period = self._period
        start = max(period, len(y) - floor(len(y) * self.calib_frac))
        errors = y[start:] - y[start - period : max(0, len(y) - period)]
        draws = np.full_like(uniform, y[-1])
        for j in range(min(period, uniform.shape[1])):
            pool = y[(len(y) + j) % period :: period]
            if not len(pool):
                continue
            weight = 0.5
            if not len(errors):
                weight = 1.0
            elif self.variant == "adaptive":
                if period == 1:
                    weight = 0.0
                elif len(pool) < 3:
                    weight = 0.3
            # Split the unit interval between the two pools. Reusing the
            # same uniforms across series also supports joint simulations.
            u = uniform[:, j::period]
            target = draws[:, j::period]
            seasonal = u < weight
            if weight:
                # Subtract the newest age before exponentiating to avoid underflow.
                ages = np.arange(len(pool) - 1, -1, -1) * period
                cdf = np.exp(-self.decay * ages).cumsum()
                cdf = weight * (cdf / cdf[-1])
                target[seasonal] = pool[np.searchsorted(cdf, u[seasonal], side="right")]
            if weight < 1:
                positions = (u[~seasonal] - weight) / (1 - weight)
                indices = np.minimum((positions * len(errors)).astype(int), len(errors) - 1)
                target[~seasonal] = pool[-1] + errors[indices]
        return draws

    def predict_frame(
        self,
        state: pl.DataFrame,
        future: pl.DataFrame,
        keys: Sequence[str],
        time: str,
        quantiles: Sequence[float] | None = None,
        *,
        components: bool = False,
    ) -> pl.DataFrame:
        """Return seasonal point forecasts and finite-sample mixture quantiles."""
        levels = normalize_quantiles(quantiles)
        period = self._period
        parts = []
        for part, y in _groups(state, future.select(*keys, time), keys, time):
            indices = len(y) - period + np.arange(len(part)) % period
            point = y[np.maximum(indices, -1)]
            if components:
                center = (y[-period:].sum() + max(0, period - len(y)) * y[-1]) / period
                parts.append(
                    part.with_columns(
                        trend=pl.lit(float(center)),
                        seasonal=pl.Series(point - center),
                        covariates=pl.lit(0.0),
                    )
                )
                continue
            columns = [pl.Series("pred", point)]
            if levels:
                uniform = np.random.default_rng(self.seed).random((self.n_samples, len(part)))
                draws = self._draw(y, uniform)
                draws.sort(axis=0)
                columns.extend(pl.Series(qname(q), _quantile(draws, q)) for q in levels)
            parts.append(part.hstack(columns))
        return pl.concat(parts)

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
        """Draw from the same mixture used for the native prediction intervals."""
        from zukunft.uncertainty.sampling import sample_frame

        panel = restrict(sampler.panel, fit.keys)
        state = fit.data
        if sampler.update:
            scaled = apply_transforms(self.transforms, panel, fit.states)
            training = history(scaled, self.inputs(scaled))
            state = self.update_frame(state, training, panel.keys, panel.time, panel.target)
        parts = []
        for part, y in _groups(state, base, panel.keys, panel.time):
            u = sampler.common if sampler.joint else sampler.rng.random(sampler.common.shape)
            parts.append(sample_frame(part.with_columns(pred=pl.lit(0.0)), self._draw(y, u)))
        return invert_transforms(self.transforms, pl.concat(parts), fit.states, panel)
