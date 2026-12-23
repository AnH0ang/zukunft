"""Fit and forecast joint linear systems in the original levels of the series."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import NormalDist
from typing import TYPE_CHECKING, ClassVar, Self

import numpy as np
import polars as pl
from attrs import define, evolve, field, frozen

from zukunft.frames import name_tuple, qname
from zukunft.frames.batches import restrict
from zukunft.models.capabilities import Capabilities
from zukunft.panel import Panel, step_distance
from zukunft.transforms import apply_transforms, invert_transforms

from .alignment import Aligned, aligned

if TYPE_CHECKING:
    from zukunft.forecaster.engine import FittedModel
    from zukunft.transforms import TransformStage
    from zukunft.uncertainty.sampling import PathSampler


def lag_matrix(y: np.ndarray, rows: np.ndarray, lags: int) -> np.ndarray:
    """Concatenate all series one lag at a time, most recent first."""
    indices = rows[:, None] - np.arange(1, lags + 1)
    return y[indices].reshape(len(rows), lags * y.shape[1])


def _propagate(values: np.ndarray, weights: np.ndarray, start: int = 0) -> None:
    """Add autoregressive feedback in place to a mean or a batch of innovations."""
    for t in range(start, len(values)):
        for lag, coeff in enumerate(weights[:t], 1):
            values[t] += values[t - lag] @ coeff


@define(eq=False)
class FittedSystem:
    """Vector autoregressive coefficients, deterministic terms and innovation covariance."""

    keys: pl.DataFrame
    start: pl.Series
    known: tuple[str, ...]
    weights: np.ndarray
    effects: np.ndarray
    covariance: np.ndarray
    fitted: pl.DataFrame

    def insample(self) -> pl.DataFrame:
        """Return one-step predictions on eligible training dates."""
        return self.fitted

    def _scale(self, h: int) -> np.ndarray:
        # A unit shock to each input propagates through the same recursion as a forecast.
        responses = np.zeros((h, len(self.keys), len(self.keys)))
        responses[0] = np.eye(len(self.keys))
        _propagate(responses, self.weights)
        variances = (responses * (self.covariance @ responses)).sum(axis=1)
        return np.sqrt(np.maximum(variances.cumsum(axis=0), 0.0))

    def predict(
        self, panel: Panel, h: int, quantiles: Sequence[float] | None = None
    ) -> pl.DataFrame:
        """Forecast from the latest joint observations with marginal Gaussian quantiles."""
        data = aligned(panel, self.known, h)
        if not self.keys.equals(data.keys):
            raise ValueError("Multivariate models require exactly the series used during fit")
        p = len(self.weights)
        tail = data.y[len(data.y) - p :]
        if len(tail) < p or not np.isfinite(tail).all():
            raise ValueError(f"Prediction requires {p} complete final observations per series")
        dates = data.time.tail(h).to_frame()
        # Count from the fitted origin even when updates supply a rolling history.
        distance = step_distance(
            pl.lit(self.start).first(), pl.col(panel.time), panel.freq, panel.dtype
        )
        t = dates.select(distance + 1).to_series().to_numpy()
        trend = np.vander(t.astype(float), len(self.effects) - len(self.known), increasing=True)
        values = np.vstack((tail, np.column_stack((trend, data.x[-h:])) @ self.effects))
        _propagate(values, self.weights, p)
        mean = values[p:].T.ravel()
        result = self.keys.join(dates, how="cross").with_columns(pl.Series("pred", mean))
        if quantiles:
            scale = self._scale(h).T.ravel()
            result = result.with_columns(
                pl.Series(qname(q), mean + NormalDist().inv_cdf(q) * scale) for q in quantiles
            )
        return result


@frozen(kw_only=True)
class Multivariate:
    """Common inputs and residual sampling for joint linear models."""

    known: tuple[str, ...] = field(default=(), converter=name_tuple)
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)
    multivariate: ClassVar[bool] = True
    capabilities: ClassVar[Capabilities] = Capabilities(
        static=False, observed=False, quantiles=True, sampling=True, requires_h=False
    )

    def replace(self, **changes: object) -> Self:
        """Return a specification with updated settings."""
        return evolve(self, **changes)

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Validate the shared regressors and list all model inputs."""
        if len(set(self.known)) != len(self.known) or set(self.known) - set(panel.known):
            raise ValueError("known= requires distinct names declared in panel.known")
        return (panel.target, *self.known)

    def _fitted(
        self,
        data: Aligned,
        rows: np.ndarray,
        weights: np.ndarray,
        effects: np.ndarray,
        errors: np.ndarray,
        df: int,
    ) -> FittedSystem:
        dates = data.time.gather(rows).to_frame()
        values = (data.y[rows] - errors).T.ravel()
        fitted = data.keys.join(dates, how="cross").with_columns(pl.Series("pred", values))
        return FittedSystem(
            data.keys,
            data.time.head(1),
            self.known,
            weights,
            effects,
            errors.T @ errors / df,
            fitted,
        )

    def sample_paths(
        self, sampler: PathSampler, fit: FittedModel, base: pl.DataFrame
    ) -> pl.DataFrame:
        """Draw residual vectors and propagate shocks across series and steps."""
        panel = restrict(sampler.panel, fit.keys)
        ids = [*panel.keys, panel.time]
        state: FittedSystem = fit.data
        innovations = sampler.innovations(fit, base).sort(panel.time, "sample", *panel.keys)
        errors = innovations["error"].to_numpy(writable=True).reshape(sampler.h, sampler.n, -1)
        _propagate(errors, state.weights)
        if self.transforms:
            scaled = (
                apply_transforms(self.transforms, panel, fit.states)
                if sampler.update
                else fit.panel
            )
            point = state.predict(scaled, sampler.h)
            base = base.drop("pred").join(point, on=ids, nulls_equal=True)
        paths = (
            innovations.with_columns(pl.Series("error", errors.ravel()))
            .join(base, on=ids, nulls_equal=True)
            .with_columns((pl.col("pred") + pl.col("error")).alias("pred"))
            .drop("error")
        )
        return invert_transforms(self.transforms, paths, fit.states, panel)
