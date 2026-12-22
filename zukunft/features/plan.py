"""Validate and apply feature expressions in declaration order."""

from __future__ import annotations

import re
from collections.abc import Sequence

import polars as pl

from zukunft.panel import Length, Panel, reserved_names, steps

from .lagging import lag_frame, lag_names
from .scopes import Feature, Scope, iter_features


def reusable_expr(expr: pl.Expr) -> bool:
    """Avoid reusing random expressions, Python callbacks and volatile plugins."""
    return not re.search(
        r'"(?:Random|AnonymousFunction)"|"is_deterministic"\s*:\s*false',
        expr.meta.serialize(format="json"),
    )


def series_expr(expr: pl.Expr, panel: Panel, *, ordered: bool = True) -> pl.Expr:
    """Group only expressions that need other rows of the same series."""
    if expr.meta.is_row_separable() and expr.meta.is_length_preserving():
        return expr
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
        if scope is not None:
            if scope is not previous:
                frame = scope.reduce(frame, panel)
        elif not raw_lag and (shared is None or name not in shared):
            frame = frame.with_columns(series_expr(expr, panel, ordered=ordered))
        previous = scope
        taken.add(name)
        visible.add(name)
    frame.collect_schema()
    return frame if ordered else frame.sort(*panel.keys, panel.time)
