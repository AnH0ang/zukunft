"""Update target lags in place as a recursive forecast advances."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from attrs import define

from zukunft.panel import Panel

from .lagging import lag_names, ordered_lag
from .plan import reusable_expr, series_expr
from .scaling import rolling_source
from .scopes import Across, Feature, Window, feature_names, iter_features

_TAIL_OPTIONS = pl.QueryOptFlags.none()


def _future_rows(
    panel: Panel,
    grid: pl.LazyFrame,
    visible: list[str],
    roots: dict[str, tuple[str, int]],
    first: pl.Series,
    h: int,
) -> pl.DataFrame:
    """Gather just the rows needed by pointwise features at each forecast step."""
    first = first.cast(pl.Int64)
    positions = pl.lit(pl.int_ranges(first, first + h, eager=True).explode())
    columns = [pl.col(visible).gather(positions)]
    origin = pl.lit(first.repeat_by(h).explode()) - 1
    for name, (column, lag) in roots.items():
        source = positions - lag
        if column != panel.target:
            # At step s a held input can read at most the cutoff minus its delay.
            source = pl.min_horizontal(source, origin - panel.delay.get(column, 0))

        # A future target slot stays null until a prediction fills it. Guard
        # against negative indexing and crossing the previous series' boundary.
        source = pl.when(source.is_between(0, origin)).then(source)
        same = pl.all_horizontal(
            pl.col(key).gather(positions).eq_missing(pl.col(key).gather(source))
            for key in panel.keys
        )
        columns.append(pl.when(same).then(pl.col(column).gather(source)).alias(name))
    return grid.select(columns).collect(engine="in-memory")


@define(eq=False)
class RecursiveFeatures:
    """Refresh only newly known rows in the ordered lag columns."""

    frame: pl.DataFrame
    expressions: list[pl.Expr]
    distances: dict[str, int]
    first: pl.Series
    masks: list[pl.Expr]
    offsets: pl.Series | None
    keep: pl.Expr
    current: pl.Expr
    pointwise: bool = False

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
        if rolling_source(panel) is not None:
            return None
        roots = lag_names(features)
        expressions = []
        changing = set(roots)
        query = grid.lazy()
        visible = [*panel.keys, panel.time, *panel.static, *panel.known]
        for expr, scope in iter_features(features):
            name = expr.meta.output_name()
            if name in roots:
                continue
            if not reusable_expr(expr):
                return None
            if scope is None:
                value = series_expr(expr, panel)
            elif isinstance(scope, (Window, Across)) and lookback is None:
                value = scope.bind(expr, panel)
            else:
                # History reductions need the panel cutoff. Bounded scopes
                # must follow the moving series tails of the full plan.
                return None
            inputs = expr.meta.root_names()
            if lookback is None and changing.isdisjoint(inputs):
                # Calendar features and other non-lag inputs are identical at
                # every step unless the evaluation window moves with the step.
                query = query.with_columns(value)
                visible.append(name)
            else:
                changing.add(name)
                expressions.append(value)

        # The supplied grid is sorted and extended through h. With an
        # irregular future, row offsets may not equal forecast steps.
        first = (grid["__step"] == 1).arg_true()
        if not (first + h - 1).equals((grid["__step"] == h).arg_true()):
            return None
        distances = {name: k for name, (c, k) in roots.items() if c == panel.target}
        masks: list[pl.Expr] = []
        slots = None
        keep = current = pl.lit(True)
        # A pointwise expression can run on just this step's rows. Older lags
        # outside a bounded history still need the moving window's masks.
        within = lookback is None or all(
            k <= lookback and panel.delay.get(c, 0) < lookback for c, k in roots.values()
        )
        if within and all(
            expr.meta.is_length_preserving() and expr.meta.is_row_separable()
            for expr in expressions
        ):
            raw = _future_rows(panel, query, visible, roots, first, h)
            future = pl.int_range(0, raw.height, h, dtype=pl.get_index_type(), eager=True)
            return cls(raw, expressions, distances, future, masks, slots, keep, current, True)
        if len(distances) != len(roots):
            # A reduction also needs the changing observation clamp on past rows.
            return None

        extra: list[pl.Series] = []
        if lookback is not None:
            # At the evaluation row, a raw lag inside the lookback is
            # already aligned. Only earlier rows read by a derived expression
            # and lags longer than the retained history need masking.
            slot = "_zk_slot"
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
            query = query.gather(indices)
            first = (slots == 1).arg_true()
            slots = slots.alias(slot)
            extra = [slots]
            offset = pl.col(slot)
            keep = offset >= -lookback
            current = offset == 0
            derived_inputs = {c for expr in expressions for c in expr.meta.root_names()}
            masks = [
                pl.when(offset >= k - lookback).then(pl.col(name)).alias(name)
                for name, k in distances.items()
                if name in derived_inputs or k > lookback
            ]
        raw = (
            query.select(
                *visible,
                *extra,
                *(ordered_lag(panel.keys, c, k).alias(name) for name, (c, k) in roots.items()),
            )
            .set_sorted(panel.keys[0])
            .collect(engine="in-memory")
        )
        return cls(raw, expressions, distances, first, masks, slots, keep, current)

    def rows(self, names: list[str], step: int) -> pl.DataFrame:
        """Return one row of requested features per series at the given forecast step."""
        if not self.expressions and not self.masks:
            return self.frame[names][self.first + (step - 1)]
        if self.pointwise:
            query = self.frame.lazy().gather(self.first + (step - 1))
        elif self.offsets is not None:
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
            query = query.filter(self.current)
        elif not self.pointwise:
            return query.select(names).gather(self.first + (step - 1)).collect(engine="in-memory")
        # A step or bounded window is already materialized and projected.
        return query.select(names).collect(engine="in-memory", optimizations=_TAIL_OPTIONS)

    def update(self, step: int, h: int, predictions: pl.Series) -> None:
        """Write predictions into the lag columns that will read them at later steps."""
        for name, lag in self.distances.items():
            if step + lag <= h:
                # Only row s+k can read prediction s from a lag-k column.
                idx = self.frame.get_column_index(name)
                col = self.frame.drop_in_place(name)
                positions = self.first + (step + lag - 1)
                self.frame.insert_column(idx, col.scatter(positions, predictions))
