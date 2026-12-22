"""Build lag references and align them to the information available at each origin."""

from __future__ import annotations

import re
from collections.abc import Sequence

import polars as pl

from zukunft.panel import Panel

from .scaling import rolling_scale, rolling_source
from .scopes import Feature, iter_features

_LAG = re.compile(r"(.+)_lag([1-9]\d*)$")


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
    """
    return [lag(column, k) for k in ks]


def lag_names(features: Sequence[Feature]) -> dict[str, tuple[str, int]]:
    """Map lag references in the feature expressions to source columns and distances."""
    references = {}
    for expr, _ in iter_features(features):
        for root in expr.meta.root_names():
            if match := _LAG.fullmatch(root):
                references[root] = (match[1], int(match[2]))
    return references


def _same_series(keys: tuple[str, ...], distance: int) -> pl.Expr:
    # In key/time order, equal endpoint keys imply all intervening rows
    # belong to this series. The shifted values handle the leading nulls.
    return pl.all_horizontal(pl.col(key).eq_missing(pl.col(key).shift(distance)) for key in keys)


def ordered_lag(keys: tuple[str, ...], column: str, distance: int) -> pl.Expr:
    """Shift a column in key and time order without crossing series boundaries."""
    return pl.when(_same_series(keys, distance)).then(pl.col(column).shift(distance))


def lag_frame(
    panel: Panel,
    roots: dict[str, tuple[str, int]],
    step: int,
    observed_step: int,
    ordered: bool,
) -> tuple[pl.LazyFrame, bool]:
    """Return visible columns and lags, and whether the rows are in key/time order."""
    visible = [*panel.keys, panel.time, *panel.static, *panel.known]
    if not roots:
        return panel.frame.select(visible), ordered or panel._masked is not None

    # A direct horizon or reporting delay can clamp many lags to the
    # same source row. Shift once, then alias the result in feature order.
    unique: dict[tuple[str, int], str] = {}
    aliases = {}
    for name, (column, lag) in roots.items():
        if column == panel.target:
            clamp = step
        elif column in panel.observed:
            clamp = observed_step + panel.delay.get(column, 0)
        else:
            raise ValueError(
                f"lag({column!r}) requires a target or observed column. "
                "Use pl.col for known inputs."
            )
        aliases[name] = unique.setdefault((column, max(lag, clamp)), name)

    frame, ordered = _shift_columns(panel, visible, unique, step, ordered)
    if len(unique) < len(roots):
        frame = frame.select(*visible, *(pl.col(c).alias(name) for name, c in aliases.items()))
    return frame, ordered


def _shift_columns(
    panel: Panel,
    visible: list[str],
    distances: dict[tuple[str, int], str],
    step: int,
    ordered: bool,
) -> tuple[pl.LazyFrame, bool]:
    source = rolling_source(panel)
    if ordered or source is not None:
        frame = panel.frame
        divisor = f"{panel.target}_lag0"
        if source is not None:
            if not ordered:
                frame = frame.sort(*panel.keys, panel.time)
            raw, n = source
            # Lag names are reserved in a panel. Use the unused zero lag
            # to share one divisor across all target shifts at this origin.
            scale = rolling_scale(panel, raw, n, step, ordered=True)
            frame = frame.with_columns(scale.alias(divisor))
        columns = []
        for (column, k), name in distances.items():
            if source is not None and column == panel.target:
                # Recursive predictions have no raw observation yet.
                scaled = pl.col(source[0]).shift(k) / pl.col(divisor)
                value = pl.when(_same_series(panel.keys, k)).then(
                    pl.coalesce(scaled, pl.col(column).shift(k))
                )
            else:
                value = ordered_lag(panel.keys, column, k)
            columns.append(value.alias(name))
        return frame.select(*visible, *columns), True

    # Small materialized frames cost less to shift directly in a window
    # than to plan two alternatives. Never scan a lazy source for its size.
    small = panel._eager_height is not None and panel._eager_height < 4096
    if small:
        columns = [
            pl.col(column).shift(k).over(panel.keys, order_by=panel.time).alias(name)
            for (column, k), name in distances.items()
        ]
        return panel.frame.select(*visible, *columns), False

    # For single keys, a lazy scalar predicate selects exactly one branch.
    # An already sorted source avoids grouping, sorting and list copies.
    base = panel._unsorted
    fast = None
    if len(panel.keys) == 1:
        key = pl.col(panel.keys[0])
        time = pl.col(panel.time)
        in_order = (
            key.is_sorted()
            & time.is_not_null().all()
            & ~((time < time.shift()) & key.eq_missing(key.shift())).any()
        )
        aligned = [
            ordered_lag(panel.keys, column, k).alias(name)
            for (column, k), name in distances.items()
        ]
        fast = base.filter(in_order).select(*visible, *aligned)
        base = base.filter(~in_order)

    # Sort inside each series, then sort just the distinct keys. Explode
    # the aligned lists together to avoid sorting a wide frame per lag.
    inputs = dict.fromkeys(column for column, _ in distances)
    lagged = [pl.col(column).list.shift(k).alias(name) for (column, k), name in distances.items()]
    frame = (
        base.group_by(panel.keys)
        .agg(
            pl.col(panel.time).sort(),
            *(pl.col(c).sort_by(panel.time) for c in (*panel.static, *panel.known, *inputs)),
        )
        .sort(panel.keys)
        .select(*visible, *lagged)
        .explode([panel.time, *panel.static, *panel.known, *distances.values()])
    )
    if fast is not None:
        frame = pl.concat([fast, frame], parallel=False).set_sorted(panel.keys[0])
    return frame, True
