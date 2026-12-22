"""Threshold counts, crossings and runs."""

from __future__ import annotations

import polars as pl

from .expressions import Column, feature_alias, input_expr


def count_above(x: Column, t: float) -> pl.Expr:
    """Return the fraction of observations greater than or equal to a threshold.

    The result lies between zero and one for a nonempty series.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    t
        Inclusive lower threshold.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 2, 4]})
    >>> df.select(ts.count_above("value", 2)).item()
    0.75
    """
    y = input_expr(x)
    return (y >= t).mean().alias(feature_alias(x, "count_above", t=t))


def count_above_mean(x: Column) -> pl.Expr:
    """Count observations strictly greater than the series mean.

    Values equal to the mean contribute zero.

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
    >>> df.select(ts.count_above_mean("value")).item()
    3
    """
    y = input_expr(x)
    return (y > y.mean()).sum().alias(feature_alias(x, "count_above_mean"))


def count_below(x: Column, t: float) -> pl.Expr:
    """Return the fraction of observations less than or equal to a threshold.

    The result lies between zero and one for a nonempty series.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    t
        Inclusive upper threshold.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 2, 4]})
    >>> df.select(ts.count_below("value", 2)).item()
    0.75
    """
    y = input_expr(x)
    return (y <= t).mean().alias(feature_alias(x, "count_below", t=t))


def count_below_mean(x: Column) -> pl.Expr:
    """Count observations strictly less than the series mean.

    Values equal to the mean contribute zero.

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
    >>> df.select(ts.count_below_mean("value")).item()
    2
    """
    y = input_expr(x)
    return (y < y.mean()).sum().alias(feature_alias(x, "count_below_mean"))


def longest_strike_above_mean(x: Column) -> pl.Expr:
    """Find the longest run of consecutive observations strictly above the mean.

    An observation equal to the mean breaks a run. Return zero if no observation exceeds
    the mean.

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
    >>> df.select(ts.longest_strike_above_mean("value")).item()
    3
    """
    y = input_expr(x)
    runs = (y > y.mean()).rle()
    lengths = runs.struct.field("len").filter(runs.struct.field("value"))
    return lengths.max().fill_null(0).alias(feature_alias(x, "longest_strike_above_mean"))


def longest_strike_below_mean(x: Column) -> pl.Expr:
    """Find the longest run of consecutive observations strictly below the mean.

    An observation equal to the mean breaks a run. Return zero if no observation falls
    below the mean.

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
    >>> df.select(ts.longest_strike_below_mean("value")).item()
    1
    """
    y = input_expr(x)
    runs = (y < y.mean()).rle()
    lengths = runs.struct.field("len").filter(runs.struct.field("value"))
    return lengths.max().fill_null(0).alias(feature_alias(x, "longest_strike_below_mean"))


def number_crossing_m(x: Column, m: float) -> pl.Expr:
    """Count transitions between values above a level and values at or below it.

    Both upward and downward transitions count. Equality belongs to the lower side.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    m
        Reference level in the same units as the observations.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 2]})
    >>> df.select(ts.number_crossing_m("value", 2)).item()
    2
    """
    y = input_expr(x)
    return ((y > m) != (y.shift(1) > m)).sum().alias(feature_alias(x, "number_crossing_m", m=m))


def range_count(x: Column, min: float, max: float) -> pl.Expr:
    """Count observations in a half-open interval.

    Values equal to the lower bound count. Values equal to the upper bound are excluded.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    min
        Inclusive lower bound.
    max
        Exclusive upper bound.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.range_count("value", 0, 2)).item()
    2
    """
    y = input_expr(x)
    return (
        y.is_between(min, max, closed="left")
        .sum()
        .alias(feature_alias(x, "range_count", min=min, max=max))
    )


def value_count(x: Column, value: float) -> pl.Expr:
    """Count observations equal to a specified value.

    The comparison uses exact equality after conversion to floating point.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    value
        Numeric value to count.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.value_count("value", 2)).item()
    2
    """
    y = input_expr(x)
    return (y == value).sum().alias(feature_alias(x, "value_count", value=value))
