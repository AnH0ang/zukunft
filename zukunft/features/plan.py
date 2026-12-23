"""Validate and apply feature expressions in declaration order."""

from __future__ import annotations

import re
from collections.abc import Collection, Sequence

import polars as pl

from zukunft.panel import Length, Panel, reserved_names, steps

from .lagging import lag_frame, lag_names
from .scaling import rolling_source
from .scopes import Across, Feature, History, Scope, Window, iter_features


def reusable_expr(expr: pl.Expr, scope: Scope | None = None) -> bool:
    """Keep callbacks, custom scopes and volatile expressions out of cached plans."""
    if scope is not None and type(scope) not in (Window, History, Across):
        return False
    return expr.meta.is_column() or not re.search(
        r'"(?:Random|AnonymousFunction)"|"is_deterministic"\s*:\s*false',
        expr.meta.serialize(format="json"),
    )


def series_expr(expr: pl.Expr, panel: Panel, *, ordered: bool = True) -> pl.Expr:
    """Group only expressions that need other rows of the same series."""
    try:
        if expr.meta.is_length_preserving():
            if expr.meta.is_row_separable():
                return expr
            if ordered:
                return expr.over(panel.keys, mapping_strategy="explode")
    except pl.exceptions.ColumnNotFoundError:
        # Polars cannot always infer callback output lengths without a schema.
        # Resolve them in the original per-series context instead.
        pass
    return expr.over(panel.keys, order_by=None if ordered else panel.time)


def featurize(
    panel: Panel,
    features: Sequence[Feature],
    step: Length = 1,
    observed_step: Length | None = None,
    *,
    ordered: bool = False,
    shared: pl.DataFrame | None = None,
) -> pl.LazyFrame:
    """Build features in declaration order, optionally on a sorted prediction grid."""
    horizon = steps(step, panel.freq)
    observed = steps(observed_step, panel.freq) if observed_step is not None else horizon
    if not min(horizon, observed):
        raise ValueError("Feature step must be positive.")
    roots = lag_names(features)
    needed = roots if shared is None else {k: v for k, v in roots.items() if k not in shared}
    frame, ordered = lag_frame(panel, needed, horizon, observed, ordered)
    if shared is not None:
        # Direct blocks reuse columns evaluated on this same ordered grid.
        frame = frame.with_columns(shared.get_columns())

    taken = set(panel.frame.collect_schema().names())
    visible = {*panel.keys, panel.time, *panel.static, *panel.known, *roots}
    previous: Scope | None = None
    for expr, scope in iter_features(features):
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
        if name in taken or (reserved_names(name) and not raw_lag):
            raise ValueError(
                f"Feature {name!r} duplicates a column or reserved name. Give it a unique alias."
            )
        unknown = set(expr.meta.root_names()) - visible
        if unknown:
            raise ValueError(
                f"Feature {name!r} cannot read {sorted(unknown)}. "
                "Use lag() for target and observed values."
            )
        taken.add(name)
        visible.add(name)
        if raw_lag or (shared is not None and name in shared):
            continue
        if scope is None:
            frame = frame.with_columns(series_expr(expr, panel, ordered=ordered))
        elif scope is not previous:
            if type(scope) is Window or type(scope) is History:
                frame = scope.reduce(frame, panel, ordered=ordered)
            else:
                frame = scope.reduce(frame, panel)
                # An extension may return the rows in a different order.
                ordered = ordered and type(scope) is Across
        previous = scope
    frame.collect_schema()
    return frame if ordered else frame.sort(*panel.keys, panel.time)


def shared_features(
    panel: Panel, features: Sequence[Feature], names: tuple[str, ...], clamps: Collection[int]
) -> pl.DataFrame | None:
    """Compute horizon-independent columns once on an ordered Direct grid."""
    if len(clamps) < 2 or rolling_source(panel) is not None:
        return None

    # A lag stays fixed if even the last block reads its original distance.
    # Other expressions can reuse any earlier fixed result, including a lag
    # referenced only inside another feature.
    last = max(clamps)
    fixed = {
        name
        for name, (column, k) in lag_names(features).items()
        if k >= last + panel.delay.get(column, 0)
    }
    plan: list[Feature] = [pl.col(name) for name in sorted(fixed)]
    available = {*panel.keys, panel.time, *panel.known, *panel.static, *fixed}
    previous = None
    for expr, scope in iter_features(features):
        if scope is None:
            if expr.meta.is_column():
                continue
            group = (expr,)
        else:
            # A reduction scope is evaluated as a unit. Never cache only
            # part of a group or assume a custom reduction is deterministic.
            if type(scope) not in (Window, History, Across):
                return None
            if scope is previous:
                continue
            previous = scope
            group = scope.expressions
            if any(e.meta.output_name() not in names for e in group):
                continue
        if all(available.issuperset(e.meta.root_names()) and reusable_expr(e) for e in group):
            plan.append(expr if scope is None else scope)
            outputs = {e.meta.output_name() for e in group}
            fixed.update(outputs)
            available.update(outputs)

    columns = [name for name in names if name in fixed]
    if not columns:
        return None
    return featurize(panel, plan, ordered=True).select(columns).collect(engine="in-memory")
