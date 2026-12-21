"""Shared behavior for combinations of named and nested forecasters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import polars as pl

from ..._utils import Spec, qcols
from ...panel import Panel


@dataclass(frozen=True, init=False)
class _Named(Spec, ABC):
    """Combine the outputs of other named models in the same forecast."""

    members: tuple[str, ...]
    cv: Any

    @property
    def _learned(self) -> bool:
        return True

    @abstractmethod
    def _fit(self, bt: pl.DataFrame, panel: Panel) -> Any: ...

    @abstractmethod
    def _aggregate(self, frame: pl.DataFrame, state: Any, name: str) -> pl.DataFrame: ...


def _fit_inner(model: Any, panel: Panel, h: int, q: tuple) -> Any:
    from ...forecaster import Forecaster

    return Forecaster({"inner": model}).fit(panel, h, q)


class _Nested(Spec, ABC):
    """Fit independent child forecasters and combine their values on the same grid."""

    @abstractmethod
    def _fit(self, panel: Panel, h: int, q: tuple) -> tuple: ...

    @abstractmethod
    def _reduce(self, values: pl.Expr) -> pl.Expr: ...

    def _panels(self, panel: Panel, fits: tuple) -> tuple[Panel, ...]:
        return (panel,) * len(fits)

    def _predict(self, fits: tuple, panel: Panel, h: int, q: tuple, update: bool) -> pl.DataFrame:
        panels = self._panels(panel, fits) if update else (None,) * len(fits)
        parts = [
            inner.predict(h=h, quantiles=q, data=data)
            for inner, data in zip(fits, panels, strict=True)
        ]
        values = pl.col("pred", *qcols(parts[0]))
        return pl.concat(parts).group_by(*panel.keys, panel.time).agg(self._reduce(values))
