"""Reductions for location, scale and magnitude."""

from __future__ import annotations

import polars as pl

from .expressions import Column, feature_alias, input_expr


def abs_energy(x: Column) -> pl.Expr:
    """Sum the squares of the observations.

    Each observation contributes its squared magnitude. An empty input gives zero.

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
    >>> df = pl.DataFrame({"value": [1, None, -2, 3]})
    >>> df.select(ts.abs_energy("value")).item()
    14.0
    """
    y = input_expr(x)
    return (y.pow(2).sum()).alias(feature_alias(x, "abs_energy"))


def absolute_maximum(x: Column) -> pl.Expr:
    """Find the largest absolute value in the series.

    A large negative observation can determine the result. An empty input gives null.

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
    >>> df = pl.DataFrame({"value": [-6, 3, 1]})
    >>> df.select(ts.absolute_maximum("value")).item()
    6.0
    """
    y = input_expr(x)
    return (y.abs().max()).alias(feature_alias(x, "absolute_maximum"))


def length(x: Column) -> pl.Expr:
    """Count the non-null observations.

    The result excludes leading nulls introduced by a lag.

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
    >>> df = pl.DataFrame({"value": [1, None, 3]})
    >>> df.select(ts.length("value")).item()
    2
    """
    y = input_expr(x)
    return (y.len()).alias(feature_alias(x, "length"))


def maximum(x: Column) -> pl.Expr:
    """Find the largest observed value.

    Return null for an empty series.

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
    >>> df.select(ts.maximum("value")).item()
    3.0
    """
    y = input_expr(x)
    return (y.max()).alias(feature_alias(x, "maximum"))


def mean(x: Column) -> pl.Expr:
    """Calculate the arithmetic mean of the observations.

    Each non-null value receives equal weight. Return null for an empty series.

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
    >>> df.select(ts.mean("value")).item()
    1.8
    """
    y = input_expr(x)
    return (y.mean()).alias(feature_alias(x, "mean"))


def mean_n_absolute_max(x: Column, number_of_maxima: int) -> pl.Expr:
    """Average the largest absolute observations, including ties as separate entries.

    The result is null when fewer observations are available than requested.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    number_of_maxima
        Positive number of magnitudes to average.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.mean_n_absolute_max("value", 2)).item()
    2.5
    """
    y = input_expr(x)
    return (
        pl.when(y.len() >= number_of_maxima).then(y.abs().top_k(number_of_maxima).mean())
    ).alias(feature_alias(x, "mean_n_absolute_max", number_of_maxima=number_of_maxima))


def median(x: Column) -> pl.Expr:
    """Find the middle value of the ordered observations.

    An even number of observations gives the average of the two middle values. An empty
    series gives null.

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
    >>> df.select(ts.median("value")).item()
    2.0
    """
    y = input_expr(x)
    return (y.median()).alias(feature_alias(x, "median"))


def minimum(x: Column) -> pl.Expr:
    """Find the smallest observed value.

    Return null for an empty series.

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
    >>> df.select(ts.minimum("value")).item()
    1.0
    """
    y = input_expr(x)
    return (y.min()).alias(feature_alias(x, "minimum"))


def quantile(x: Column, q: float) -> pl.Expr:
    """Estimate a quantile by linear interpolation between sorted observations.

    The endpoints give the minimum and maximum. A probability of 0.5 gives the median.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    q
        Probability between zero and one, inclusive.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.quantile("value", 0.5)).item()
    2.0
    """
    y = input_expr(x)
    return (y.quantile(q, interpolation="linear")).alias(feature_alias(x, "quantile", q=q))


def root_mean_square(x: Column) -> pl.Expr:
    """Take the square root of the mean squared observation.

    The result has the same units as the observations and gives equal weight to opposite
    signs.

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
    >>> round(df.select(ts.root_mean_square("value")).item(), 4)
    1.9494
    """
    y = input_expr(x)
    return (y.pow(2).mean().sqrt()).alias(feature_alias(x, "root_mean_square"))


def standard_deviation(x: Column) -> pl.Expr:
    """Compute the population standard deviation.

    Divide the sum of squared deviations by the number of observations before taking its
    square root. A single value gives zero.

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
    >>> round(df.select(ts.standard_deviation("value")).item(), 4)
    0.7483
    """
    y = input_expr(x)
    return (y.std(ddof=0)).alias(feature_alias(x, "standard_deviation"))


def sum_values(x: Column) -> pl.Expr:
    """Sum the observed values with their original signs.

    An empty series gives zero.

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
    >>> df.select(ts.sum_values("value")).item()
    9.0
    """
    y = input_expr(x)
    return (y.sum()).alias(feature_alias(x, "sum_values"))


def variance(x: Column) -> pl.Expr:
    """Compute the population variance of the observations.

    Divide the sum of squared deviations from the mean by the observation count. A
    single observation gives zero.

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
    >>> df.select(ts.variance("value")).item()
    0.56
    """
    y = input_expr(x)
    return (y.var(ddof=0)).alias(feature_alias(x, "variance"))


def variation_coefficient(x: Column) -> pl.Expr:
    """Divide the population standard deviation by the arithmetic mean.

    The result preserves the sign of the mean. A zero mean gives null.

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
    >>> round(df.select(ts.variation_coefficient("value")).item(), 4)
    0.4157
    """
    y = input_expr(x)
    return (pl.when(y.mean() != 0).then(y.std(ddof=0) / y.mean())).alias(
        feature_alias(x, "variation_coefficient")
    )
