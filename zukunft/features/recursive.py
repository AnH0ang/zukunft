"""Update target lags in place as a recursive forecast advances."""

from __future__ import annotations

from collections.abc import Sequence

import polars as pl
from attrs import define

from zukunft.panel import Panel, steps

from .lagging import lag_names, ordered_lag
from .plan import reusable_expr, series_expr
from .scaling import rolling_source
from .scopes import Across, Feature, Window, feature_names, iter_features

_TAIL_OPTIONS = pl.QueryOptFlags.none()


def _forecast_starts(panel: Panel, grid: pl.DataFrame, h: int) -> pl.Series | None:
    """Find contiguous forecast blocks or fall back on an irregular future."""
    offsets = grid["__step"]
    positions = (offsets > 0).arg_true()
    if positions.is_empty() or len(positions) % h:
        return None
    first = positions.gather_every(h)
    last = positions.gather_every(h, offset=h - 1)
    expected = pl.int_range(0, len(positions), eager=True) % h + 1
    if not (first + (h - 1)).equals(last) or not offsets.gather(positions).equals(expected):
        return None
    # Check both ends of each contiguous series once, so every lag can
    # use the same integer bounds even with composite or nullable keys.
    keys = grid[list(panel.keys)]
    if not keys[(last + 1).shift(1, fill_value=0)].equals(keys[last]):
        return None
    return first


def _forecast_rows(
    panel: Panel,
    grid: pl.LazyFrame,
    visible: list[str],
    roots: dict[str, tuple[str, int]],
    first: pl.Series,
    h: int,
    history: int,
) -> tuple[pl.DataFrame, pl.Series]:
    """Gather forecast rows and the preceding lag values used by bounded windows."""
    first = first.cast(pl.Int64)
    end = first + h
    boundary = end.shift(1, fill_value=0)
    start = (first - history).clip(lower_bound=boundary) if history else first
    lengths = end - start
    positions = pl.lit(pl.int_ranges(start, end, eager=True).explode())
    columns = [pl.col(visible).gather(positions)]
    origin = pl.lit(first.repeat_by(lengths).explode()) - 1
    lower = pl.lit(boundary.repeat_by(lengths).explode())
    for name, (column, lag) in roots.items():
        source = positions - lag
        if column != panel.target:
            # At step s a held input can read at most the cutoff minus its delay.
            source = pl.min_horizontal(source, origin - panel.delay.get(column, 0))

        # A future target slot stays null until a prediction fills it. Guard
        # against negative indexing and crossing the previous series' boundary.
        source = pl.when(source.is_between(lower, origin)).then(source)
        columns.append(pl.col(column).gather(source).alias(name))
    frame = grid.select(columns).set_sorted(panel.keys[0]).collect(engine="in-memory")
    return frame, (lengths.cum_sum() - h).cast(pl.get_index_type())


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
    stepwise: bool = False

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
        first = _forecast_starts(panel, grid, h)
        if first is None:
            return None
        roots = lag_names(features)
        expressions = []
        # A lag can gather its source directly. Additional history is needed
        # only for reductions computed from these lag values.
        depth = dict.fromkeys(roots, 0)
        bounded = True
        across = False
        query = grid.lazy()
        visible = [*panel.keys, panel.time, *panel.static, *panel.known]
        for expr, scope in iter_features(features):
            name = expr.meta.output_name()
            if name in roots:
                continue
            if not reusable_expr(expr, scope):
                return None
            if scope is None:
                value = series_expr(expr, panel)
            elif isinstance(scope, Window) and lookback is None:
                value = scope.bind(expr, panel, ordered=True)
            elif isinstance(scope, Across) and lookback is None:
                value = scope.bind(expr, panel)
            else:
                # History reductions need the panel cutoff. Bounded scopes
                # must follow the moving series tails of the full plan.
                return None
            inputs = expr.meta.root_names()
            if lookback is None and depth.keys().isdisjoint(inputs):
                # Calendar features and other non-lag inputs are identical at
                # every step unless the evaluation window moves with the step.
                query = query.with_columns(value)
                visible.append(name)
            else:
                expressions.append(value)
                previous = max((depth.get(c, 0) for c in inputs), default=0)
                if isinstance(scope, Window) and scope.n is not None:
                    # Chained windows need the sum of their trailing offsets.
                    previous += steps(scope.n, panel.freq) - 1
                elif isinstance(scope, Across) and panel._has_fixed_cutoff:
                    # A common cutoff puts every row at this time in this step.
                    across = True
                elif not (value.meta.is_length_preserving() and value.meta.is_row_separable()):
                    bounded = False
                depth[name] = previous

        distances = {name: k for name, (c, k) in roots.items() if c == panel.target}
        masks: list[pl.Expr] = []
        slots = None
        keep = current = pl.lit(True)
        # A stepwise expression can run on just this step's rows. Older lags
        # outside a bounded history still need the moving window's masks.
        within = lookback is None or all(
            k <= lookback and panel.delay.get(c, 0) < lookback for c, k in roots.values()
        )
        history = max(depth.values(), default=0)
        observed = len(distances) != len(roots)
        # A cross-series reduction on past rows may need a longer tail from
        # another series. Observed lags also change their clamp on past rows.
        if within and bounded and (not history or not (across or observed)):
            raw, future = _forecast_rows(panel, query, visible, roots, first, h, history)
            return cls(
                raw,
                expressions,
                distances,
                future,
                masks,
                slots,
                keep,
                current,
                stepwise=history == 0,
            )
        if observed:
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
        if self.stepwise:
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
        elif not self.stepwise:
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
