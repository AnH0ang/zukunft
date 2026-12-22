"""Fit and forecast through a selection procedure."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, overload

import polars as pl

from zukunft.forecaster import Fitted
from zukunft.frames import Frame
from zukunft.panel import Length, Panel

if TYPE_CHECKING:
    from .routing import Routes


class BaseProcedure(ABC):
    """Forecast by fitting the chosen procedure at the current cutoff."""

    @abstractmethod
    def fit(
        self, panel: Panel, h: Length, quantiles: Sequence[float] | None = None
    ) -> Fitted | Routes:
        """Train the chosen forecaster or one forecaster per matching route."""

    @overload
    def forecast(
        self,
        panel: Panel,
        h: Length,
        quantiles: Sequence[float] | None = None,
        *,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: None = None,
    ) -> pl.DataFrame: ...
    @overload
    def forecast(
        self,
        panel: Panel,
        h: Length,
        quantiles: Sequence[float] | None = None,
        *,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame: ...
    def forecast(
        self,
        panel: Panel,
        h: Length,
        quantiles: Sequence[float] | None = None,
        *,
        data: Panel | None = None,
        where: pl.Expr | None = None,
        sink: str | Path | None = None,
    ) -> Frame:
        """Fit and predict at the requested horizon."""
        return self.fit(panel, h, quantiles).predict(data=data, where=where, sink=sink)
