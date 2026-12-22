"""Repeated observations and distinct values."""

from __future__ import annotations

import polars as pl

from .expressions import Column, feature_alias, input_expr


def has_duplicate(x: Column) -> pl.Expr:
    """Test whether any observed value occurs more than once.

    Dropped nulls never count as duplicates.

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
    >>> df.select(ts.has_duplicate("value")).item()
    True
    """
    y = input_expr(x)
    return (y.n_unique() != y.len()).alias(feature_alias(x, "has_duplicate"))


def has_duplicate_max(x: Column) -> pl.Expr:
    """Test whether the maximum occurs more than once.

    Repeated observations below the maximum do not affect the result.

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
    >>> df.select(ts.has_duplicate_max("value")).item()
    False
    """
    y = input_expr(x)
    return ((y == y.max()).sum() > 1).alias(feature_alias(x, "has_duplicate_max"))


def has_duplicate_min(x: Column) -> pl.Expr:
    """Test whether the minimum occurs more than once.

    Repeated observations above the minimum do not affect the result.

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
    >>> df.select(ts.has_duplicate_min("value")).item()
    True
    """
    y = input_expr(x)
    return ((y == y.min()).sum() > 1).alias(feature_alias(x, "has_duplicate_min"))


def percentage_of_reoccurring_datapoints_to_all_datapoints(x: Column) -> pl.Expr:
    """Return the fraction of observations whose value appears more than once.

    Count every occurrence of each repeated value. The denominator is the total number
    of observations.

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
    >>> df = pl.DataFrame({"value": [1, 1, 1, 2, 3]})
    >>> feature = ts.percentage_of_reoccurring_datapoints_to_all_datapoints("value")
    >>> df.select(feature).item()
    0.6
    """
    y = input_expr(x)
    return (
        y.is_duplicated()
        .mean()
        .alias(feature_alias(x, "percentage_of_reoccurring_datapoints_to_all_datapoints"))
    )


def percentage_of_reoccurring_values_to_all_values(x: Column) -> pl.Expr:
    """Return the fraction of distinct values that appear more than once.

    Count each repeated value once. The denominator is the number of distinct values.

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
    >>> df = pl.DataFrame({"value": [1, 1, 1, 2, 3]})
    >>> feature = ts.percentage_of_reoccurring_values_to_all_values("value")
    >>> round(df.select(feature).item(), 4)
    0.3333
    """
    y = input_expr(x)
    return (y.filter(y.is_duplicated()).n_unique() / y.n_unique()).alias(
        feature_alias(x, "percentage_of_reoccurring_values_to_all_values")
    )


def ratio_value_number_to_time_series_length(x: Column) -> pl.Expr:
    """Divide the number of distinct values by the number of observations.

    A nonempty series with no repeated value gives one.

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
    >>> df.select(ts.ratio_value_number_to_time_series_length("value")).item()
    0.6
    """
    y = input_expr(x)
    return (y.n_unique() / y.len()).alias(
        feature_alias(x, "ratio_value_number_to_time_series_length")
    )


def sum_of_reoccurring_data_points(x: Column) -> pl.Expr:
    """Sum every observation whose value occurs more than once.

    A value occurring three times contributes three times its magnitude with its
    original sign.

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
    >>> df = pl.DataFrame({"value": [1, 1, 1, 2, 3]})
    >>> df.select(ts.sum_of_reoccurring_data_points("value")).item()
    3.0
    """
    y = input_expr(x)
    return (
        y.filter(y.is_duplicated()).sum().alias(feature_alias(x, "sum_of_reoccurring_data_points"))
    )


def sum_of_reoccurring_values(x: Column) -> pl.Expr:
    """Sum the distinct values that occur more than once.

    Each repeated value contributes once, regardless of how often it occurs.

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
    >>> df = pl.DataFrame({"value": [1, 1, 1, 2, 3]})
    >>> df.select(ts.sum_of_reoccurring_values("value")).item()
    1.0
    """
    y = input_expr(x)
    return (
        y.filter(y.is_duplicated())
        .unique()
        .sum()
        .alias(feature_alias(x, "sum_of_reoccurring_values"))
    )
