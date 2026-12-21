"""Polars feature expressions and reduction scopes."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, ClassVar

import polars as pl

from ._utils import Spec, names
from .panel import Length, Panel, _reserved, steps

__all__ = ["lag", "lags", "window", "history", "across", "fourier", "holidays"]

_LAG = re.compile(r"(.+)_lag([1-9]\d*)$")
_TAIL_OPTIONS = pl.QueryOptFlags.none()


def lag(column: str, k: int) -> pl.Expr:
    """Return a reference to a past target or observed value.

    Parameters
    ----------
    column
        Target or observed column name.
    k
        Positive lag in steps.

    Returns
    -------
    pl.Expr
        A column expression resolved by Panel.featurize.

    Examples
    --------
    >>> lag("sales", 7).meta.output_name()
    'sales_lag7'
    """
    if (
        not isinstance(column, str)
        or not column
        or not isinstance(k, int)
        or isinstance(k, bool)
        or k < 1
    ):
        raise ValueError("lag requires a column name and a positive integer number of steps.")
    return pl.col(f"{column}_lag{k}")


def lags(column: str, *ks: int) -> list[pl.Expr]:
    """Build several lag references for a single column.

    Parameters
    ----------
    column
        Target or observed column name.
    *ks
        Positive lags in steps, one per expression.

    Returns
    -------
    list of pl.Expr
        One expression per lag.

    Examples
    --------
    >>> len(lags("sales", 1, 7))
    2
    """
    return [lag(column, k) for k in ks]


@dataclass(frozen=True)
class Scope(Spec, ABC):
    """Reduction and the rows it can read."""

    expressions: tuple[pl.Expr, ...]
    fdr: float | None = None
    kind: ClassVar[str]
    full_history: ClassVar[bool] = False
    cross_series: ClassVar[bool] = False

    @abstractmethod
    def reduce(self, frame: pl.LazyFrame, panel: Panel) -> pl.LazyFrame:
        """Add the scoped features to the visible columns in one operation."""


def _exprs(expr: pl.Expr | Sequence[pl.Expr]) -> tuple[pl.Expr, ...]:
    return (expr,) if isinstance(expr, pl.Expr) else tuple(expr)


@dataclass(frozen=True)
class _Window(Scope):
    kind = "window"
    n: Length | None = None

    def __post_init__(self) -> None:
        if isinstance(self.n, int) and self.n < 1:
            raise ValueError("window length must be positive or None.")

    def reduce(self, frame: pl.LazyFrame, panel: Panel) -> pl.LazyFrame:
        n = steps(self.n, panel.freq) if self.n is not None else 2**32
        index = "_zk_window_index"
        keys = panel.keys
        indexed = frame.with_columns(
            pl.int_range(pl.len()).over(keys, order_by=panel.time).alias(index)
        )
        agg = (
            indexed.sort(*keys, index)
            .rolling(index, period=f"{n}i", group_by=keys)
            .agg(self.expressions)
        )
        return indexed.join(agg, on=[*keys, index], how="left", nulls_equal=True).drop(index)


def window(expr: pl.Expr | Sequence[pl.Expr], n: Length | None = None) -> _Window:
    """Reduce over trailing rows within a series.

    Parameters
    ----------
    expr
        One or more aggregation expressions.
    n
        Window length. Leave unset for an expanding window.

    Returns
    -------
    Scope
        A feature with row-specific trailing history.

    Examples
    --------
    >>> feature = window(lag("y", 1).sum().alias("total"), 7)
    """
    return _Window(_exprs(expr), n=n)


@dataclass(frozen=True)
class _History(Scope):
    kind = "history"
    full_history = True

    def reduce(self, frame: pl.LazyFrame, panel: Panel) -> pl.LazyFrame:
        keys = panel.keys
        hist = (
            frame.join(panel._cutoffs(), on=keys, how="left", nulls_equal=True)
            .filter(pl.col(panel.time) <= pl.col("cutoff"))
            .drop("cutoff")
        )
        agg = hist.sort(*keys, panel.time).group_by(keys).agg(self.expressions)
        return frame.join(agg, on=keys, how="left", nulls_equal=True)


def history(expr: pl.Expr | Sequence[pl.Expr]) -> _History:
    """Summarize training history once per series.

    Parameters
    ----------
    expr
        Aggregation expression or expressions.

    Returns
    -------
    Scope
        Features computed up to the training cutoff.

    Examples
    --------
    >>> feature = history(lag("y", 1).std().alias("volatility"))
    """
    return _History(_exprs(expr))


@dataclass(frozen=True)
class _Across(Scope):
    kind = "across"
    cross_series = True
    by: tuple[str, ...] = ()

    def reduce(self, frame: pl.LazyFrame, panel: Panel) -> pl.LazyFrame:
        if not set(self.by) <= set((*panel.keys, *panel.static, *panel.known)):
            raise ValueError("across by= must be series keys, static or known columns.")
        return frame.with_columns(e.over(panel.time, *self.by) for e in self.expressions)


def across(expr: pl.Expr | Sequence[pl.Expr], by: str | Sequence[str] | None = None) -> _Across:
    """Reduce over series observed at a common time.

    Parameters
    ----------
    expr
        One or more aggregation expressions.
    by
        Optional grouping columns for independent reductions at each time.

    Returns
    -------
    Scope
        A cross-series feature.

    Examples
    --------
    >>> feature = across(lag("y", 1).mean().alias("regional"), by="region")
    """
    return _Across(_exprs(expr), by=tuple(names(by)))


def fourier(time: str, season: float, order: int) -> list[pl.Expr]:
    """Construct sine and cosine harmonics on the ordered time grid.

    Parameters
    ----------
    time
        Timestamp column name.
    season
        Period in steps, including fractional periods.
    order
        Number of sine and cosine pairs.

    Returns
    -------
    list of pl.Expr
        Sine and cosine columns, starting at phase zero.

    Examples
    --------
    >>> len(fourier("date", season=365.25, order=3))
    6
    """
    if not math.isfinite(season) or season <= 0 or not isinstance(order, int) or order < 1:
        raise ValueError("fourier needs a positive period and a positive integer order.")
    phase = (pl.col(time).rank("dense") - 1) * (math.tau / season)
    return [
        expr
        for i in range(1, order + 1)
        for expr in (
            (phase * i).sin().alias(f"{time}_sin{i}"),
            (phase * i).cos().alias(f"{time}_cos{i}"),
        )
    ]


@lru_cache(maxsize=32)
def _calendar(country: str) -> pl.Series:
    try:
        from holidays import country_holidays
    except ImportError as error:
        raise ImportError("Install zukunft[holidays] to build a holiday calendar.") from error
    days = country_holidays(country, years=range(1900, 2201))
    return pl.Series(sorted(days), dtype=pl.Date)


def holidays(time: str, country: str, distance: bool = False) -> list[pl.Expr]:
    """Look up country holidays on a calendar spanning 1900 to 2200.

    Parameters
    ----------
    time
        Date column name.
    country
        Country code understood by the holidays package.
    distance
        Include calendar days since the previous holiday and until the next.

    Returns
    -------
    list of pl.Expr
        A flag and optional distances to the next and from the previous holiday.

    Examples
    --------
    >>> from importlib.util import find_spec
    >>> if find_spec("holidays"):
    ...     assert len(holidays("date", "DE", distance=True)) == 3
    """
    calendar = _calendar(country)
    day = pl.col(time).cast(pl.Date)
    h = pl.lit(calendar)
    result = [day.is_in(h.implode()).alias("is_holiday")]
    if distance:
        next_idx = h.search_sorted(day, side="left")
        prev_idx = h.search_sorted(day, side="right").cast(pl.Int64) - 1
        after = h.gather(pl.when(next_idx < len(calendar)).then(next_idx))
        before = h.gather(pl.when(prev_idx >= 0).then(prev_idx))
        result.extend(
            [
                (after - day).dt.total_days().alias("to_holiday"),
                (day - before).dt.total_days().alias("since_holiday"),
            ]
        )
    return result


def _features(items: Sequence[Any]) -> Iterator[tuple[pl.Expr, Scope | None]]:
    for item in items:
        if isinstance(item, pl.Expr):
            yield item, None
        elif isinstance(item, Scope):
            for expr in item.expressions:
                yield expr, item
        elif isinstance(item, (list, tuple)):
            yield from _features(item)
        else:
            raise TypeError("features must contain Polars expressions, lists or scoped reductions.")


def feature_names(features: Sequence[Any]) -> list[str]:
    return [expr.meta.output_name() for expr, _ in _features(features)]


def lag_names(features: Sequence[Any]) -> dict[str, tuple[str, int]]:
    references = {}
    for expr, _ in _features(features):
        for root in expr.meta.root_names():
            if match := _LAG.fullmatch(root):
                references[root] = (match[1], int(match[2]))
    return references


def has_across(features: Sequence[Any]) -> bool:
    return any(s is not None and s.cross_series for _, s in _features(features))


def _ordered_lag(keys: tuple[str, ...], column: str, distance: int) -> pl.Expr:
    # In key/time order, equal endpoint keys imply all intervening rows
    # belong to this series. The shifted value handles the leading nulls.
    same = pl.all_horizontal(pl.col(key).eq_missing(pl.col(key).shift(distance)) for key in keys)
    return pl.when(same).then(pl.col(column).shift(distance))


@dataclass
class _RecursiveFeatures:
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
        features: Sequence[Any],
        h: int,
        lookback: int | None = None,
    ) -> _RecursiveFeatures | None:
        # Observed lags change their clamps at every step. Rolling scales
        # and scoped reductions also need their original panel context.
        roots = lag_names(features)
        if _rolling_source(panel) is not None or any(c != panel.target for c, _ in roots.values()):
            return None
        expressions = []
        derived_inputs = set()
        for expr, scope in _features(features):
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
        extra = []
        slot = "_zk_slot"
        distances = {name: k for name, (_, k) in roots.items()}
        masks = []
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
            *(_ordered_lag(panel.keys, c, k).alias(name) for name, (c, k) in roots.items()),
        ).set_sorted(panel.keys[0])
        return cls(raw, expressions, distances, first, masks, slots, keep, current)

    def rows(self, names: list[str], step: int) -> pl.DataFrame:
        # The full source already lives in memory. Apply every derived
        # expression in declaration order before taking the requested rows.
        if not self.expressions and not self.masks:
            return self.frame[names][self.first + step - 1]
        if self.offsets is not None:
            # Offsets are relative to the row being scored. This keeps
            # the feature expressions independent of the requested step.
            idx = self.frame.get_column_index(self.offsets.name)
            self.frame.replace_column(idx, self.offsets - step)
        query = self.frame.lazy()
        if self.offsets is not None:
            query = query.filter(self.keep).with_columns(self.masks)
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
        for name, lag in self.distances.items():
            if step + lag <= h:
                # Only row s+k can read prediction s from a lag-k column.
                idx = self.frame.get_column_index(name)
                col = self.frame.drop_in_place(name)
                self.frame.insert_column(idx, col.scatter(self.first + step + lag - 1, predictions))


def featurize(
    panel: Panel,
    features: Sequence[Any],
    step: Length = 1,
    observed_step: Length | None = None,
    *,
    ordered: bool = False,
) -> pl.LazyFrame:
    """Build features in declaration order, optionally on a sorted prediction grid."""
    s = steps(step, panel.freq)
    obs = steps(observed_step, panel.freq) if observed_step is not None else s
    if not min(s, obs):
        raise ValueError("Feature step must be positive.")
    roots = lag_names(features)
    source = _rolling_source(panel)
    # Small materialized frames cost less to shift directly in a window
    # than to plan two alternatives. Never scan a lazy source for its size.
    small = panel._eager_height is not None and panel._eager_height < 4096
    grouped = bool(roots) and source is None and not ordered and not small
    lag_cols = []
    aligned = []
    for name, (col, k) in roots.items():
        if col not in (panel.target, *panel.observed):
            raise ValueError(
                f"lag({col!r}) requires a target or observed column. Use pl.col for known inputs."
            )
        clamp = s if col == panel.target else obs + panel.delay.get(col, 0)
        distance = max(k, clamp)
        if ordered and source is None:
            value = _ordered_lag(panel.keys, col, distance)
        elif grouped:
            value = pl.col(col).list.shift(distance)
            if len(panel.keys) == 1:
                aligned.append(_ordered_lag(panel.keys, col, distance).alias(name))
        else:
            value = pl.col(col).shift(distance).over(panel.keys, order_by=panel.time)
        if source is not None and col == panel.target:
            raw, n = source
            shifted = pl.col(raw).shift(distance).over(panel.keys, order_by=panel.time)
            value = pl.coalesce(shifted / _rolling_scale(panel, raw, n, s), value)
        lag_cols.append(value.alias(name))
    if grouped:
        # Sort each series in its aggregation, then sort just the distinct
        # keys. Exploding these aligned lists gives key/time order without
        # sorting a wide frame or computing another window for each lag.
        base = panel._masked if panel._masked is not None else panel.frame
        inputs = dict.fromkeys(col for col, _ in roots.values())
        fallback = base
        fast = None
        if aligned:
            # One lazy scalar predicate selects exactly one branch. A
            # preordered source avoids grouping, sorting and list copies.
            key = pl.col(panel.keys[0])
            t = pl.col(panel.time)
            in_order = (
                key.is_sorted()
                & t.is_not_null().all()
                & ~((t < t.shift()) & key.eq_missing(key.shift())).any()
            )
            fast = base.filter(in_order).select(
                *panel.keys, panel.time, *panel.static, *panel.known, *aligned
            )
            fallback = base.filter(~in_order)
        frame = (
            fallback.group_by(panel.keys)
            .agg(
                pl.col(panel.time).sort(),
                *(pl.col(c).sort_by(panel.time) for c in (*panel.static, *panel.known, *inputs)),
            )
            .sort(panel.keys)
            .select(*panel.keys, panel.time, *panel.static, *panel.known, *lag_cols)
            .explode([panel.time, *panel.static, *panel.known, *roots])
        )
        if fast is not None:
            frame = pl.concat([fast, frame], parallel=False).set_sorted(panel.keys[0])
    else:
        frame = panel.frame.select(*panel.keys, panel.time, *panel.static, *panel.known, *lag_cols)
    ordered = ordered or grouped
    taken = set(panel.frame.collect_schema().names())
    visible = {*panel.keys, panel.time, *panel.static, *panel.known, *roots}
    previous: Scope | None = None
    for expr, scope in _features(features):
        if expr.meta.has_multiple_outputs():
            raise ValueError(
                "Each feature must have a single name. Reduce selectors and assign an alias."
            )
        name = expr.meta.output_name()
        if not expr.meta.is_column() and re.search(
            r'"(?:Over|Window)"\s*:', expr.meta.serialize(format="json")
        ):
            raise ValueError(
                f"Feature {name!r} contains .over(). Use across() for a cross-series reduction."
            )
        raw_lag = name in roots and expr.meta.is_column() and scope is None
        if name in taken or (_reserved(name) and not raw_lag):
            raise ValueError(
                f"Feature {name!r} duplicates a column or reserved name. Give it a unique alias."
            )
        unknown = set(expr.meta.root_names()) - visible
        if unknown:
            raise ValueError(
                f"Feature {name!r} cannot read {sorted(unknown)}. Use lag() for target and observed values."
            )
        if scope is not None:
            if scope is not previous:
                frame = scope.reduce(frame, panel)
                ordered = False
        elif not raw_lag:
            # Sorted contiguous groups need no scatter back to row positions.
            # Scalar reductions still need broadcasting across the group.
            if ordered and expr.meta.is_length_preserving():
                value = expr.over(panel.keys, mapping_strategy="explode")
            else:
                value = expr.over(panel.keys, order_by=panel.time)
            frame = frame.with_columns(value)
        previous = scope
        taken.add(name)
        visible.add(name)
    frame.collect_schema()
    return frame if ordered else frame.sort(*panel.keys, panel.time)


def select_relevant(features: Sequence[Any], df: pl.DataFrame, target: str) -> set[str]:
    """Return FRESH candidates excluded by testing on this fold's labels."""
    groups: dict[float, list[str]] = {}
    for expr, scope in _features(features):
        if scope is not None and scope.fdr is not None and expr.meta.output_name() in df:
            groups.setdefault(scope.fdr, []).append(expr.meta.output_name())
    if not groups:
        return set()
    import numpy as np
    from scipy import stats

    excluded = set()
    for fdr, columns in groups.items():
        pvalues = []
        for name in columns:
            x, y = df.select(name, target).drop_nulls().to_numpy().T
            xvals, yvals = np.unique(x), np.unique(y)
            if min(xvals.size, yvals.size) < 2:
                p = 1.0
            elif xvals.size == yvals.size == 2:
                p = stats.fisher_exact(stats.contingency.crosstab(x, y).count).pvalue
            elif xvals.size == 2:
                p = stats.ks_2samp(*(y[x == v] for v in xvals)).pvalue
            elif yvals.size == 2:
                p = stats.mannwhitneyu(*(x[y == v] for v in yvals)).pvalue
            else:
                p = stats.kendalltau(x, y).pvalue
            pvalues.append(p if np.isfinite(p) else 1.0)
        adjusted = stats.false_discovery_control(pvalues, method="by")
        excluded.update(name for name, val in zip(columns, adjusted, strict=True) if val > fdr)
    return excluded


def _rolling_source(panel: Panel) -> tuple[str, int] | None:
    for name in panel.frame.collect_schema():
        if name.startswith("_zk_mean_abs_"):
            return name, int(name.rsplit("_", 1)[1])
    return None


def _rolling_scale(panel: Panel, source: str, n: int, step: int) -> pl.Expr:
    avg = (
        pl.col(source)
        .abs()
        .shift(step)
        .rolling_mean(n, min_samples=1)
        .over(panel.keys, order_by=panel.time)
    )
    return pl.when(avg > 0).then(avg).otherwise(1.0)


def rebase(panel: Panel, step: int) -> Panel:
    """Adjust row-wise target scales to the forecast origin of a direct model."""
    if step == 1:
        return panel
    source = _rolling_source(panel)
    if source is None:
        return panel
    col, n = source
    y = pl.col(col) / _rolling_scale(panel, col, n, step)
    return panel.replace(frame=panel.frame.with_columns(y.alias(panel.target)))
