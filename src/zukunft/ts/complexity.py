"""Entropy, complexity and subsequence similarity."""

from __future__ import annotations

import json
from collections.abc import Sequence

import polars as pl

from ..base.expressions import numerical
from .expressions import Column, Params, feature_alias, input_expr, kernel_expr


def approximate_entropy(x: Column, m: int, r: float) -> pl.Expr:
    """Estimate how often similar patterns stay similar for one more observation.

    Compare mean log match frequencies for lengths m and m + 1, including self-matches.
    Return their absolute difference. A nonempty series with at most m + 1 values gives
    zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    m
        Positive pattern length in observations.
    r
        Nonnegative tolerance as a multiple of the population standard deviation.
        Every pair of positions must agree within this tolerance.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> round(df.select(ts.approximate_entropy("value", m=2, r=0.2)).item(), 4)
    0.2877
    """
    y = input_expr(x)
    return (
        numerical(y, "calculate", kind="approximate_entropy", params=json.dumps(dict(m=m, r=r)))
    ).alias(feature_alias(x, "approximate_entropy", m=m, r=r))


def binned_entropy(x: Column, max_bins: int) -> pl.Expr:
    """Calculate the Shannon entropy of a histogram of the observations.

    Use natural logarithms and ignore empty bins. Constant observations occupy one bin
    and give zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    max_bins
        Number of equal-width bins spanning the observed range.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> round(df.select(ts.binned_entropy("value", 2)).item(), 4)
    0.673
    """
    y = input_expr(x)
    return (
        numerical(y, "calculate", kind="binned_entropy", params=json.dumps(dict(max_bins=max_bins)))
    ).alias(feature_alias(x, "binned_entropy", max_bins=max_bins))


def cid_ce(x: Column, normalize: bool) -> pl.Expr:
    """Measure series complexity with the Euclidean norm of first differences.

    The unscaled result is the square root of the sum of squared changes. A constant
    series gives zero in both modes.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    normalize
        Divide by the population standard deviation when true.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> round(df.select(ts.cid_ce("value", True)).item(), 4)
    2.6726
    """
    y = input_expr(x)
    return (
        (y.diff().pow(2).sum().sqrt() / y.std(ddof=0)).fill_nan(0.0)
        if normalize
        else y.diff().pow(2).sum().sqrt()
    ).alias(feature_alias(x, "cid_ce", normalize=normalize))


def lempel_ziv_complexity(x: Column, bins: int) -> pl.Expr:
    """Count newly encountered symbol sequences per observation.

    Bin the values, read successive symbols until a new phrase appears and restart after
    that phrase. Divide the number of distinct phrases by the input length.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    bins
        Number of equal-width bins spanning the observed range.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.lempel_ziv_complexity("value", 2)).item()
    0.6
    """
    y = input_expr(x)
    return (
        numerical(y, "calculate", kind="lempel_ziv_complexity", params=json.dumps(dict(bins=bins)))
    ).alias(feature_alias(x, "lempel_ziv_complexity", bins=bins))


def matrix_profile(
    x: Column, param: Params[int | str] = None, **kwargs: int | str
) -> pl.Expr | list[pl.Expr]:
    """Summarize each window's distance to its nearest eligible neighbor.

    Use Euclidean distance after standardizing each window. Exclude start positions
    within one quarter of the window width rounded up. Windows without a neighbor are
    omitted. An empty profile gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Use `m` or `windows` for the
        window width. The larger value wins, with a minimum of three. Set `feature`
        to `mean`, `median`, `min`, `max`, `std`, `var`, `25%` or `75%`.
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
    >>> df = pl.DataFrame({"value": [1, 2, 3, 1, 2, 3, 1, 2, 3]})
    >>> df.select(ts.matrix_profile("value", m=3, feature="mean")).item()
    0.0
    """
    return kernel_expr(x, "matrix_profile", param, **kwargs)


def permutation_entropy(x: Column, tau: int, dimension: int) -> pl.Expr:
    """Calculate the Shannon entropy of rank patterns in sliding windows.

    Rank consecutive values within each window, retaining the order of tied values. The
    entropy uses natural logarithms. A window wider than the series gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    tau
        Positive stride between successive window starts.
    dimension
        Number of consecutive observations ranked in each window.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 3, 2, 4, 1]})
    >>> round(df.select(ts.permutation_entropy("value", 1, 2)).item(), 4)
    0.6931
    """
    y = input_expr(x)
    return (
        numerical(
            y,
            "calculate",
            kind="permutation_entropy",
            params=json.dumps(dict(tau=tau, dimension=dimension)),
        )
    ).alias(feature_alias(x, "permutation_entropy", tau=tau, dimension=dimension))


def query_similarity_count(
    x: Column,
    param: Params[float | Sequence[float] | None] = None,
    **kwargs: float | Sequence[float] | None,
) -> pl.Expr | list[pl.Expr]:
    """Count sliding windows within a Euclidean distance threshold of a query.

    Matching windows may overlap. The default standardizes the query and each window
    independently. A missing query or one with fewer than three numeric values gives
    NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Supply a numeric `query`
        sequence and an inclusive `threshold`. Set `normalize=False` to compare in
        the original units.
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
    >>> df = pl.DataFrame({"value": [1, 2, 3, 1, 2, 3, 1, 2, 3]})
    >>> feature = ts.query_similarity_count("value", query=[1, 2, 3], threshold=0.001)
    >>> df.select(feature).item()
    3.0
    """
    return kernel_expr(x, "query_similarity_count", param, **kwargs)


def sample_entropy(x: Column) -> pl.Expr:
    """Estimate how often matching pairs of observations extend to matching triples.

    Count distinct pairs of length-two windows that agree within 0.2 population standard
    deviations at every position. Return the negative natural logarithm of the ratio of
    matching triples to matching pairs. No matching pairs gives NaN. Pairs without
    matching triples give infinity.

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
    >>> df = pl.DataFrame({"value": [1, 2, 3, 1, 2, 3, 1, 2, 3]})
    >>> round(df.select(ts.sample_entropy("value")).item(), 4)
    0.3365
    """
    y = input_expr(x)
    return (numerical(y, "sample_entropy")).alias(feature_alias(x, "sample_entropy"))
