"""Update target lags in place as a recursive forecast advances."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from attrs import define

from zukunft.panel import Panel

from .lagging import lag_names, ordered_lag
from .scaling import rolling_source
from .scopes import Feature, feature_names, iter_features

_TAIL_OPTIONS = pl.QueryOptFlags.none()


@define(eq=False)
class RecursiveFeatures:
    """Keep the full, ordered lag columns and refresh only newly known rows."""

    frame: pl.DataFrame
    expressions: list[pl.Expr]
    distances: dict[str, int]
    first: pl.Series
    masks: list[pl.Expr]
    offsets: pl.Series | None
    keep: pl.Expr
    current: pl.Expr

    @classmethod
    def prepare(
        cls,
        panel: Panel,
        grid: pl.DataFrame,
        features: Sequence[Feature],
        h: int,
        lookback: int | None = None,
    ) -> RecursiveFeatures | None:
        """Build reusable lag columns or return None if each step needs a new feature plan."""
        # Observed lags change their clamps at every step. Rolling scales
        # and scoped reductions also need their original panel context.
        roots = lag_names(features)
        if rolling_source(panel) is not None or any(c != panel.target for c, _ in roots.values()):
            return None
        expressions = []
        derived_inputs = set()
        for expr, scope in iter_features(features):
            if scope is not None:
                return None
            if expr.meta.output_name() not in roots:
                derived_inputs.update(expr.meta.root_names())
                mapping = "explode" if expr.meta.is_length_preserving() else "group_to_rows"
                expressions.append(expr.over(panel.keys, mapping_strategy=mapping))

        # The supplied grid is sorted and extended through h. With an
        # irregular future, row offsets may not equal forecast steps.
        first = (grid["__step"] == 1).arg_true()
        if not (first + h - 1).equals((grid["__step"] == h).arg_true()):
            return None
        extra: list[pl.Series] = []
        slot = "_zk_slot"
        distances = {name: k for name, (_, k) in roots.items()}
        masks: list[pl.Expr] = []
        slots = None
        keep = current = pl.lit(True)
        if lookback is not None:
            # At the evaluation row, a raw lag inside the lookback is
            # already aligned. Only earlier rows read by a derived expression
            # and lags longer than the retained history need masking.
            occupied = set(grid.columns) | set(feature_names(features))
            while slot in occupied:
                slot += "_"
            # One contiguous history tail per series, including every future
            # row. Clamp its start at the previous series' end for short keys.
            origin = first.cast(pl.Int64)
            end = origin + h
            start = (origin - lookback).clip(lower_bound=end.shift(1, fill_value=0))
            indices = pl.int_ranges(start, end, eager=True).explode()
            slots = pl.int_ranges(1 + start - origin, h + 1, eager=True).explode()
            grid = grid[indices]
            first = (slots == 1).arg_true()
            slots = slots.alias(slot)
            extra = [slots]
            offset = pl.col(slot)
            keep = offset >= -lookback
            current = offset == 0
            masks = [
                pl.when(offset >= k - lookback).then(pl.col(name)).alias(name)
                for name, k in distances.items()
                if name in derived_inputs or k > lookback
            ]
        raw = grid.select(
            *panel.keys,
            panel.time,
            *panel.static,
            *panel.known,
            *extra,
            *(ordered_lag(panel.keys, c, k).alias(name) for name, (c, k) in roots.items()),
        ).set_sorted(panel.keys[0])
        return cls(raw, expressions, distances, first, masks, slots, keep, current)

    def rows(self, names: list[str], step: int) -> pl.DataFrame:
        """Return one row of requested features per series at the given forecast step."""
        # The full source already lives in memory. Apply every derived
        # expression in declaration order before taking the requested rows.
        if not self.expressions and not self.masks:
            return self.frame[names][self.first + step - 1]
        if self.offsets is not None:
            # Offsets are relative to the row being scored. This keeps
            # the feature expressions independent of the requested step.
            idx = self.frame.get_column_index(self.offsets.name)
            self.frame.replace_column(idx, self.offsets - step)
            query = self.frame.lazy().filter(self.keep).with_columns(self.masks)
        else:
            query = self.frame.lazy()
        for expr in self.expressions:
            query = query.with_columns(expr)
        if self.offsets is not None:
            # The tail is already materialized and projected. Avoid
            # repeatedly optimizing these same small windows at every step.
            return (
                query.filter(self.current)
                .select(names)
                .collect(engine="in-memory", optimizations=_TAIL_OPTIONS)
            )
        return query.select(names).gather(self.first + step - 1).collect(engine="in-memory")

    def update(self, step: int, h: int, predictions: pl.Series) -> None:
        """Write predictions into the lag columns that will read them at later steps."""
        for name, lag in self.distances.items():
            if step + lag <= h:
                # Only row s+k can read prediction s from a lag-k column.
                idx = self.frame.get_column_index(name)
                col = self.frame.drop_in_place(name)
                self.frame.insert_column(idx, col.scatter(self.first + step + lag - 1, predictions))
