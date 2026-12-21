"""Differences, derivatives and changes within quantile ranges."""

from __future__ import annotations

import polars as pl

from ._expressions import Column, _alias, _input


def _changes(x: pl.Expr, ql: float, qh: float, isabs: bool, f_agg: str) -> pl.Expr:
    if not 0 <= ql < qh <= 1:
        raise ValueError("change_quantiles requires 0 <= ql < qh <= 1.")
    low = x.quantile(ql, "linear")
    high = x.quantile(qh, "linear")
    inside = x.is_between(low, high)
    changes = x.diff().filter(inside & inside.shift(1))
    if isabs:
        changes = changes.abs()
    if f_agg == "var":
        expr = changes.var(ddof=0)
    elif f_agg == "mean":
        expr = changes.mean()
    else:
        raise ValueError("change_quantiles f_agg must be 'var' or 'mean'.")
    return pl.when(low < high).then(expr.fill_null(0.0)).otherwise(0.0)


def absolute_sum_of_changes(x: Column) -> pl.Expr:
    """Sum the absolute differences between successive observations.

    Nulls drop out before differencing. Fewer than two observations give zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.absolute_sum_of_changes("value")).item()
    4.0
    """
    y = _input(x)
    return (y.diff().abs().sum()).alias(_alias(x, "absolute_sum_of_changes"))


def change_quantiles(x: Column, ql: float, qh: float, isabs: bool, f_agg: str) -> pl.Expr:
    """Summarize changes whose two endpoints lie inside a quantile interval.

    The bounds include observations equal to the linearly interpolated quantiles.
    Intervals with equal bounds or no qualifying pair give zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    ql
        Lower probability, at least zero and strictly below qh.
    qh
        Upper probability, at most one.
    isabs
        Use absolute changes when true and signed changes otherwise.
    f_agg
        Choose `mean` or `var` for the mean or population variance of the retained
        changes.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 3, 2, 4, 5]})
    >>> df.select(ts.change_quantiles("value", 0.2, 0.8, True, "mean")).item()
    1.5
    """
    y = _input(x)
    return (_changes(y, ql, qh, isabs, f_agg)).alias(
        _alias(x, "change_quantiles", ql=ql, qh=qh, isabs=isabs, f_agg=f_agg)
    )


def mean_abs_change(x: Column) -> pl.Expr:
    """Average the absolute differences between successive observations.

    The result is null when fewer than two observations remain.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.mean_abs_change("value")).item()
    1.0
    """
    y = _input(x)
    return (y.diff().abs().mean()).alias(_alias(x, "mean_abs_change"))


def mean_change(x: Column) -> pl.Expr:
    """Average the signed differences between successive observations.

    This equals the last value minus the first, divided by the number of changes. Fewer
    than two observations give null.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [3, 1, 4, 6]})
    >>> df.select(ts.mean_change("value")).item()
    1.0
    """
    y = _input(x)
    return (y.diff().mean()).alias(_alias(x, "mean_change"))


def mean_second_derivative_central(x: Column) -> pl.Expr:
    """Compute half the mean of consecutive second differences.

    Each interior value contributes half the sum of its neighbors minus the value
    itself. Fewer than three observations give null.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [0, 1, 4, 9]})
    >>> df.select(ts.mean_second_derivative_central("value")).item()
    1.0
    """
    y = _input(x)
    return (y.diff().diff().mean() / 2).alias(_alias(x, "mean_second_derivative_central"))
