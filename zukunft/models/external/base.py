"""Fit optional forecasting libraries on ordered, cutoff-safe arrays."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Protocol, Self

import numpy as np
import polars as pl
from attrs import define, evolve, field, frozen

from zukunft.frames import name_tuple
from zukunft.models.capabilities import Capabilities
from zukunft.models.multivariate.alignment import aligned, ordered_rows
from zukunft.panel import Panel

if TYPE_CHECKING:
    from zukunft.transforms import TransformStage

type Key = tuple[object, ...]


@frozen(eq=False)
class Window:
    """One local series or a joint set of targets and shared regressors."""

    keys: pl.DataFrame
    time: pl.Series
    y: np.ndarray
    x: np.ndarray | None

    def differenced(self) -> Window:
        """Remove the leading undefined differences on a common time axis."""
        complete = ~np.isnan(self.y.reshape(len(self.time), -1)).any(axis=1)
        start = int(np.argmax(complete))
        return Window(
            self.keys,
            self.time.slice(start),
            self.y[start:],
            self.x[start:] if self.x is not None else None,
        )

    def rows(self, dates: pl.Series, columns: dict[str, np.ndarray]) -> pl.DataFrame:
        """Convert time-by-series matrices to the long forecast schema."""
        result = self.keys.join(dates.to_frame(), how="cross")
        for name, values in columns.items():
            if values.shape != (len(dates), len(self.keys)) and not (
                len(self.keys) == 1 and values.shape == (len(dates),)
            ):
                raise ValueError(f"Unexpected {name} shape from forecast library")
            result = result.with_columns(pl.Series(name, values.T.ravel(), dtype=pl.Float64))
        return result

    def matches(self, other: Window) -> bool:
        """Check fitted observations separately from future scenario values."""
        return (
            self.keys.equals(other.keys)
            and self.time.equals(other.time)
            and np.array_equal(self.y, other.y)
            and (
                self.x is other.x
                or (self.x is not None and other.x is not None and np.array_equal(self.x, other.x))
            )
        )


def _windows(
    spec: External, panel: Panel, h: int
) -> Iterator[tuple[Key, Window, pl.Series, np.ndarray | None]]:
    differenced = any(getattr(stage, "differenced", False) for stage in spec.transforms)
    known = spec.known
    if spec.multivariate:
        data = aligned(panel, known, h)
        if not data.eligible.all():
            raise ValueError("Joint external models require unflagged history")
        n = len(data.y)
        window = Window(data.keys, data.time.head(n), data.y, data.x[:n] if known else None)
        if differenced:
            window = window.differenced()
        yield (), window, data.time.tail(h), data.x[n:] if known else None
        return

    rows = ordered_rows(panel, known, h)
    for key, group in rows.partition_by(panel.keys, as_dict=True).items():
        n = len(group) - h
        if (
            n < 1
            or group[panel.time][n - 1] != group["cutoff"][0]
            or group["_zk_flag"].head(n).any()
        ):
            raise ValueError("External models require unflagged history through the cutoff")
        x = group.select(pl.col(*known).cast(pl.Float64)).to_numpy() if known else None
        if x is not None and not np.isfinite(x).all():
            raise ValueError("External models require finite known values through the horizon")
        window = Window(
            group.select(panel.keys).head(1),
            group[panel.time].head(n),
            group[panel.target].head(n).cast(pl.Float64).to_numpy(),
            x[:n] if x is not None else None,
        )
        if differenced:
            window = window.differenced()
        yield key, window, group[panel.time].tail(h), x[n:] if x is not None else None


class _Backend(Protocol):
    """Fitted per-window interface shared by the optional libraries."""

    def forecast(
        self, dates: pl.Series, x: np.ndarray | None, quantiles: Sequence[float]
    ) -> dict[str, np.ndarray]: ...

    def insample(self) -> np.ndarray: ...


@define(eq=False)
class FittedExternal:
    """Fitted estimators, keyed by their training series."""

    spec: External
    models: dict[Key, tuple[Window, _Backend]]

    def predict(
        self, panel: Panel, h: int, quantiles: Sequence[float] | None = None
    ) -> pl.DataFrame:
        """Forecast at the fitted origin with the requested future regressors."""
        parts = []
        for key, window, dates, x in _windows(self.spec, panel, h):
            if key not in self.models or not self.models[key][0].matches(window):
                raise ValueError("Refit the external model after changing its training history")
            result = self.models[key][1].forecast(dates, x, quantiles or ())
            parts.append(window.rows(dates, result))
        return pl.concat(parts)

    def insample(self) -> pl.DataFrame:
        """Align one-step fitted values after any initial lag window."""
        parts = []
        for window, model in self.models.values():
            values = model.insample()
            rows = window.rows(window.time, {"pred": values})
            parts.append(rows.filter(pl.col("pred").is_finite()))
        return pl.concat(parts)


@frozen(kw_only=True)
class External(ABC):
    """Common role and transform handling for optional external estimators."""

    known: tuple[str, ...] = field(default=(), converter=name_tuple)
    transforms: tuple[TransformStage, ...] = field(default=(), converter=tuple)
    multivariate: bool = field(default=False, init=False)

    @property
    def capabilities(self) -> Capabilities:
        """Return the input roles and native interval support."""
        return Capabilities(
            local=not self.multivariate,
            static=False,
            observed=False,
            quantiles=True,
            requires_h=False,
        )

    def replace(self, **changes: object) -> Self:
        """Return a new estimator specification with updated settings."""
        return evolve(self, **changes)

    def inputs(self, panel: Panel) -> tuple[str, ...]:
        """Resolve the target and selected numeric regressors."""
        if len(set(self.known)) != len(self.known) or set(self.known) - set(panel.known):
            raise ValueError("known= requires distinct names declared in panel.known")
        if any(not panel.frame.collect_schema()[name].is_numeric() for name in self.known):
            raise ValueError("External models require numeric known columns")
        return (panel.target, *self.known)

    @abstractmethod
    def fit_window(self, window: Window, h: int) -> _Backend:
        """Train a fresh estimator for one set of targets."""

    def fit(self, panel: Panel, h: int, quantiles: Sequence[float] | None = None) -> FittedExternal:
        """Train at the panel cutoff and retain the series order for prediction."""
        models = {}
        for key, window, _, _ in _windows(self, panel, 0):
            if not np.isfinite(window.y).all():
                raise ValueError("External models require finite target history")
            models[key] = (window, self.fit_window(window, h))
        return FittedExternal(self, models)
