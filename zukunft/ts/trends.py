"""Regression trends and fitted drift coefficients."""

from __future__ import annotations

import json

import polars as pl

from ..base.expressions import numerical
from .expressions import Column, Params, feature_alias, input_expr, kernel_expr


def agg_linear_trend(
    x: Column, param: Params[int | str] = None, **kwargs: int | str
) -> pl.Expr | list[pl.Expr]:
    """Fit a straight line to summaries of consecutive chunks.

    The fit uses zero-based chunk indices and includes a shorter final chunk. Fewer than
    two chunks give NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `chunk_len` to the
        number of observations per chunk. Choose the reduction with `f_agg`. Options
        include `mean`, `median`, `min`, `max`, `var`, `std`, `25%` and `75%`. Use
        `attr` to choose `slope`, `intercept`, `rvalue`, `pvalue` or `stderr`. The
        p-value tests a zero slope and the standard error refers to the slope.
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
    >>> df = pl.DataFrame({"value": [1, 2, 3, 4, 5, 6]})
    >>> feature = ts.agg_linear_trend("value", attr="slope", chunk_len=2, f_agg="mean")
    >>> df.select(feature).item()
    2.0
    """
    return kernel_expr(x, "agg_linear_trend", param, **kwargs)


def friedrich_coefficients(
    x: Column, param: Params[int] = None, **kwargs: int
) -> pl.Expr | list[pl.Expr]:
    """Extract a coefficient of the polynomial relating observed levels to changes.

    Group successive changes by quantile bins of their starting values. Fit a polynomial
    to the mean level and mean change in each bin. Tied bin boundaries or too few
    populated bins give NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Specify the polynomial
        degree `m`, number of quantile bins `r` and zero-based `coeff`. Index zero
        selects the highest power and index `m` selects the constant.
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
    >>> df = pl.DataFrame({"value": [2, 3, 1, 5, 4, 8, 7, 9, 6]})
    >>> round(df.select(ts.friedrich_coefficients("value", m=1, r=4, coeff=0)).item(), 4)
    -0.5959
    """
    return kernel_expr(x, "friedrich_coefficients", param, **kwargs)


def linear_trend(x: Column, param: Params[str] = None, **kwargs: str) -> pl.Expr | list[pl.Expr]:
    """Fit a least-squares trend against zero-based observation positions.

    The slope measures change per retained observation. Fewer than two observations give
    NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Use `attr` to choose
        `slope`, `intercept`, `rvalue`, `pvalue` or `stderr`. The p-value tests a
        zero slope and the standard error refers to the slope.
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
    >>> df = pl.DataFrame({"value": [2, 4, 6, 8]})
    >>> df.select(ts.linear_trend("value", attr="slope")).item()
    2.0
    """
    return kernel_expr(x, "linear_trend", param, **kwargs)


def linear_trend_timewise(
    x: Column, param: Params[str] = None, **kwargs: str
) -> pl.Expr | list[pl.Expr]:
    """Estimate a linear trend in units of one regular time step.

    This expression receives a value series only. It assumes equally spaced retained
    observations and fits against their positions. Resample irregular timestamps first
    or convert the slope to the desired time unit.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Use `attr` to choose
        `slope`, `intercept`, `rvalue`, `pvalue` or `stderr`. The p-value tests a
        zero slope and the standard error refers to the slope.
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
    >>> df = pl.DataFrame({"value": [8, 6, 4, 2]})
    >>> df.select(ts.linear_trend_timewise("value", attr="slope")).item()
    -2.0
    """
    return kernel_expr(x, "linear_trend_timewise", param, **kwargs)


def max_langevin_fixed_point(x: Column, r: int, m: int) -> pl.Expr:
    """Find the largest real part among the roots of the fitted drift polynomial.

    Estimate the polynomial from mean first differences in quantile bins of the starting
    levels. Repeated bin edges, insufficient bins or a zero leading coefficient give
    NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    r
        Number of quantile bins. The fit needs more populated bins than the
        polynomial degree.
    m
        Positive polynomial degree.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [2, 3, 1, 5, 4, 8, 7, 9, 6]})
    >>> round(df.select(ts.max_langevin_fixed_point("value", r=4, m=1)).item(), 4)
    5.714
    """
    y = input_expr(x)
    return (
        numerical(
            y, "calculate", kind="max_langevin_fixed_point", params=json.dumps(dict(r=r, m=m))
        )
    ).alias(feature_alias(x, "max_langevin_fixed_point", r=r, m=m))
