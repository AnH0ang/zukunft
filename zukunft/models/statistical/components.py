"""Combine separately fitted statistical components on a shared time grid."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import polars as pl
from attrs import frozen

from zukunft.models.window import Window

from .base import Statistical
from .forecast_known_values import ForecastKnownValues


def component_inputs(models: Sequence[Statistical]) -> tuple[str, ...]:
    """Collect known columns in declaration order across component kernels."""
    known = []
    for model in models:
        if not isinstance(model, Statistical) or isinstance(model, ForecastKnownValues):
            raise TypeError("Components must be fitted Statistical models")
        if model.transforms:
            raise ValueError("Set transforms on the combined model before decomposition")
        known.extend(model.known)
    return tuple(dict.fromkeys(known))


def _frame(dates: pl.Series, x: np.ndarray | None, known: tuple[str, ...]) -> pl.DataFrame:
    # Panel reserves these names, so they cannot collide with known regressors.
    rows = pl.DataFrame({"model": 0, "step": dates})
    if x is not None:
        rows = rows.hstack(pl.DataFrame(x, schema=list(known), orient="row"))
    return rows


@frozen(eq=False)
class FittedComponents:
    """Fitted per-component states with one combination rule for both time axes."""

    fits: tuple[tuple[Statistical, pl.DataFrame], ...]
    known: tuple[str, ...]
    method: str
    weights: tuple[float, ...] | None

    def _combine(self, values: list[np.ndarray]) -> np.ndarray:
        if self.method == "mean":
            return np.average(values, axis=0, weights=self.weights)
        return {"sum": np.sum, "median": np.median, "min": np.min, "max": np.max}[self.method](
            values, axis=0
        )

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]:
        """Combine point forecasts on the requested time grid."""
        if quantiles:
            raise ValueError("Component forecasts require conformal calibration for quantiles")
        future = _frame(dates, x, self.known)
        predictions = [
            model.predict_frame(state, future, ["model"], "step")["pred"].to_numpy()
            for model, state in self.fits
        ]
        return {"pred": self._combine(predictions)}

    def insample(self) -> np.ndarray:
        """Leave the initial lags undefined until every component has a fit."""
        return self._combine([state["fitted"][0].to_numpy() for _, state in self.fits])


def fit_components(
    window: Window,
    models: Sequence[Statistical],
    components: Iterable[Sequence[float] | np.ndarray],
    method: str = "sum",
    weights: tuple[float, ...] | None = None,
) -> FittedComponents:
    """Train one statistical kernel per component on the original dates."""
    known = component_inputs(models)
    history = _frame(window.time, window.x, known)
    fits = []
    for model, values in zip(models, components, strict=True):
        rows = history.with_columns(pl.Series("actual", values))
        state = model.fit_frame(rows, ["model"], "step", "actual")
        fits.append((model, state))
    return FittedComponents(tuple(fits), known, method, weights)
