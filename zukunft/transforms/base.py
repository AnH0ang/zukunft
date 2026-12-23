"""Join fitted parameters and map panel columns to and from the training scale."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import ClassVar, Self

import polars as pl
from attrs import evolve, field, frozen

from zukunft.frames import name_tuple, qcols
from zukunft.panel import Names, Panel, resolve_names


def training_history(p: Panel) -> pl.LazyFrame:
    """Return rows through the cutoff with flagged targets set to null."""
    hist = p.indexed().filter(pl.col("__step") <= 0)
    if "_zk_flag" in hist.collect_schema():
        hist = hist.with_columns(
            pl.when(~pl.col("_zk_flag").fill_null(False)).then(pl.col(p.target)).alias(p.target)
        )
    return hist


def state_prefix(column: str, cols: tuple[str, ...]) -> str:
    """Qualify parameter names when a stage transforms several columns."""
    return "" if len(cols) == 1 else f"{column}_"


@frozen
class Stage(ABC):
    """An invertible transformation with parameters learned from history."""

    name: str
    by: tuple[str, ...] = field(default=(), kw_only=True, converter=name_tuple)
    on: Names | None = field(default=None, kw_only=True)
    kind: ClassVar[str]
    differenced: ClassVar[bool] = False
    _per_series: ClassVar[bool] = False
    _numeric_only: ClassVar[bool] = False
    _prefix_state: ClassVar[bool] = True

    def replace(self, **changes: object) -> Self:
        """Return a transform with the selected settings changed."""
        return evolve(self, **changes)

    @property
    def needs_history(self) -> bool:
        """Whether inversion requires the preceding stages' transformed history."""
        return self.differenced

    def input_columns(self, p: Panel) -> tuple[str, ...]:
        """Check column roles and resolve the inputs selected by this stage."""
        schema = p.frame.collect_schema()
        cols = resolve_names(schema, self.on) if self.on is not None else (p.target,)
        if set(cols) - set(schema):
            raise ValueError(f"{self.name} references an unknown column. Check on=.")
        if set(cols) & set((*p.keys, p.time)):
            raise ValueError(
                f"{self.name} cannot transform keys or time. Select value columns with on=."
            )
        if set(self.by) - set((*p.keys, *p.static)):
            raise ValueError(f"{self.name} by= requires keys or static columns.")
        return tuple(c for c in cols if not self._numeric_only or schema[c].is_numeric())

    def group_keys(self, p: Panel) -> tuple[str, ...]:
        """Return the columns identifying each set of fitted parameters."""
        return p.keys if self._per_series else self.by

    def aggregate(self, p: Panel, aggs: Sequence[pl.Expr]) -> pl.LazyFrame:
        """Evaluate parameter expressions over each group's training history."""
        if not aggs:
            return pl.LazyFrame({"_identity": [True]})
        by = self.group_keys(p)
        hist = training_history(p)
        return hist.group_by(by).agg(aggs).sort(by) if by else hist.select(aggs)

    def attach(self, frame: pl.LazyFrame, state: pl.LazyFrame, p: Panel) -> pl.LazyFrame:
        """Join fitted parameters to rows, restoring static group labels as needed."""
        by = self.group_keys(p)
        if self._prefix_state:
            state = state.rename(
                {name: f"_zk_{name}" for name in state.collect_schema() if name not in by}
            )
        if not by:
            return frame.join(state, how="cross")
        missing = set(by) - set(frame.collect_schema())
        if missing:
            labels = p.frame.group_by(p.keys).agg(pl.col(c).drop_nulls().first() for c in missing)
            frame = frame.join(labels, on=p.keys, how="left", nulls_equal=True)
        return frame.join(
            state,
            on=by,
            how="left",
            nulls_equal=True,
            maintain_order="left" if self.differenced else None,
        )

    @abstractmethod
    def fit(self, panel: Panel) -> pl.LazyFrame:
        """Return the lazy state plan for this panel."""

    def apply(self, panel: Panel, state: pl.LazyFrame) -> Panel:
        """Map the panel to the model's training scale."""
        frame = self.attach(panel.frame, state, panel)
        if self.differenced and panel._masked is None:
            frame = frame.sort(*panel.keys, panel.time)
        result = self.apply_frame(panel, frame).select(panel.frame.collect_schema().names())
        if not self.differenced:
            result = result.sort(*panel.keys, panel.time)
        return panel.replace(frame=result)

    @abstractmethod
    def apply_frame(self, p: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        """Transform the frame after joining its fitted parameters."""

    def invert(
        self, panel: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, *, future_only: bool = False
    ) -> pl.LazyFrame:
        """Return forecasts to the original target scale."""
        if panel.target not in self.input_columns(panel):
            return frame
        schema = frame.collect_schema().names()
        values = ["pred", *qcols(frame)]
        joined = self.attach(frame, state, panel)
        inverse = self._invert_future_frame if future_only else self.invert_frame
        return inverse(panel, joined, state, values).select(schema)

    def _invert_future_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Restore strictly future forecasts, skipping historical calculations where possible."""
        return self.invert_frame(p, frame, state, values)

    @abstractmethod
    def invert_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Restore the point prediction and every requested quantile."""


class BasePointTransform(Stage):
    """Apply one monotone expression to each selected column."""

    @abstractmethod
    def map_value(self, x: pl.Expr, p: Panel, prefix: str, *, reverse: bool) -> pl.Expr:
        """Map a column using its fitted parameters."""

    def apply_frame(self, p: Panel, frame: pl.LazyFrame) -> pl.LazyFrame:
        """Transform each selected column using its own fitted parameters."""
        cols = self.input_columns(p)
        return frame.with_columns(
            self.map_value(
                pl.col(c).cast(pl.Float64), p, "_zk_" + state_prefix(c, cols), reverse=False
            ).alias(c)
            for c in cols
        )

    def invert_frame(
        self, p: Panel, frame: pl.LazyFrame, state: pl.LazyFrame, values: list[str]
    ) -> pl.LazyFrame:
        """Restore predictions and quantiles using the target's fitted parameters."""
        prefix = "_zk_" + state_prefix(p.target, self.input_columns(p))
        return frame.with_columns(
            self.map_value(pl.col(c).cast(pl.Float64), p, prefix, reverse=True).alias(c)
            for c in values
        )
