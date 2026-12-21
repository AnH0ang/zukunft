"""Distribution shape, spread and symmetry."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import polars as pl

from ..base.expressions import numerical
from .expressions import Column, Params, feature_alias, input_expr


def benford_correlation(x: Column) -> pl.Expr:
    """Correlate leading-digit counts with Benford probabilities.

    Use the first significant digit of each nonzero magnitude. The reference probability
    for digit d is log10(1 + 1/d), for digits one through nine.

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
    >>> round(df.select(ts.benford_correlation("value")).item(), 4)
    0.9005
    """
    y = input_expr(x)
    return (numerical(y, "calculate", kind="benford_correlation", params="{}")).alias(
        feature_alias(x, "benford_correlation")
    )


def kurtosis(x: Column) -> pl.Expr:
    """Estimate bias-corrected excess kurtosis.

    This uses Fisher's convention, with a Gaussian reference value of zero. The
    corrected estimate requires at least four observations and nonzero variance.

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
    >>> round(df.select(ts.kurtosis("value")).item(), 4)
    -0.6122
    """
    y = input_expr(x)
    return (y.kurtosis(fisher=True, bias=False)).alias(feature_alias(x, "kurtosis"))


def large_standard_deviation(x: Column, r: float) -> pl.Expr:
    """Test whether the population standard deviation exceeds a fraction of the range.

    The comparison is strict, so a constant series returns false.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    r
        Factor multiplying the difference between the maximum and minimum.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.large_standard_deviation("value", r=0.2)).item()
    True
    """
    y = input_expr(x)
    return (y.std(ddof=0) > r * (y.max() - y.min())).alias(
        feature_alias(x, "large_standard_deviation", r=r)
    )


def ratio_beyond_r_sigma(x: Column, r: float) -> pl.Expr:
    """Measure the fraction of values beyond r standard deviations of the mean.

    Use the population standard deviation and a strict comparison on both sides of the
    mean.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    r
        Number of standard deviations defining the threshold.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.ratio_beyond_r_sigma("value", 1)).item()
    0.6
    """
    y = input_expr(x)
    return (((y - y.mean()).abs() > r * y.std(ddof=0)).mean()).alias(
        feature_alias(x, "ratio_beyond_r_sigma", r=r)
    )


def skewness(x: Column) -> pl.Expr:
    """Estimate bias-corrected skewness of the observed values.

    Positive skew indicates a longer right tail. The corrected estimate needs at least
    three observations and nonzero variance.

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
    >>> df = pl.DataFrame({"value": [1, 1, 1, 4]})
    >>> round(df.select(ts.skewness("value")).item(), 4)
    2.0
    """
    y = input_expr(x)
    return (y.skew(bias=False)).alias(feature_alias(x, "skewness"))


def symmetry_looking(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
    """Test whether the mean and median differ by less than a fraction of the range.

    The comparison uses the absolute gap and a strict inequality. A constant series
    gives false.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `r` to the fraction of
        the difference between the maximum and minimum.
    **kwargs
        Shared settings. Keys in each mapping override these values.

    Returns
    -------
    pl.Expr | list[pl.Expr]
        One named reduction for a single configuration or a list in the supplied
        order.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.symmetry_looking("value", r=0.2)).item()
    True
    """
    y = input_expr(x)

    def one(opts: Mapping[str, Any]) -> pl.Expr:
        args = {**kwargs, **opts}
        expr = (y.mean() - y.median()).abs() < args["r"] * (y.max() - y.min())
        return expr.alias(feature_alias(x, "symmetry_looking", **args))

    if param is None or isinstance(param, Mapping):
        return one(param or {})
    return [one(opts) for opts in param]


def variance_larger_than_standard_deviation(x: Column) -> pl.Expr:
    """Test whether the population variance exceeds the population standard deviation.

    For finite data this is true exactly when the population standard deviation exceeds
    one, so the result depends on the units.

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
    >>> df = pl.DataFrame({"value": [1, 4, 7]})
    >>> df.select(ts.variance_larger_than_standard_deviation("value")).item()
    True
    """
    y = input_expr(x)
    return (y.var(ddof=0) > y.std(ddof=0)).alias(
        feature_alias(x, "variance_larger_than_standard_deviation")
    )
