"""Apply the training stages in order, preserving future rows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar, Self

import polars as pl
from attrs import evolve, frozen

from zukunft.panel import Panel


@frozen
class Stage:
    """An operation on the training history."""

    name: str
    kind: ClassVar[str]
    excludes_labels: ClassVar[bool] = False

    def replace(self, **changes: object) -> Self:
        """Return a preprocessing stage with the selected settings changed."""
        return evolve(self, **changes)

    def prepare(self, panel: Panel) -> Panel:
        """Restore the grid before splitting off future rows if required."""
        return panel

    def apply(self, panel: Panel, history: pl.LazyFrame) -> pl.LazyFrame:
        """Apply the operation to the available training rows."""
        return history


def preprocess(stages: Sequence[Stage], panel: Panel) -> Panel:
    """Compile preprocessing operations while leaving the future untouched."""
    if not stages:
        return panel
    # Grid preparation is idempotent and can otherwise duplicate the input plan.
    for stage in stages:
        ready = stage.prepare(panel)
        if ready is not panel:
            panel = ready
            break
    indexed = panel.with_cutoff()
    available = pl.col(panel.time) <= pl.col("cutoff")
    history = indexed.filter(available).drop("cutoff")
    future = indexed.filter(~available).drop("cutoff")
    for stage in stages:
        history = stage.apply(panel, history)
    return panel.replace(
        frame=pl.concat([history, future], how="diagonal_relaxed").sort(*panel.keys, panel.time)
    )
