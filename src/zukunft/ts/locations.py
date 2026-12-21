"""Extrema, peaks and the location of mass and energy."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

import polars as pl

from ..base.expressions import numerical
from .expressions import Column, Params, feature_alias, input_expr


def energy_ratio_by_chunks(
    x: Column, param: Params = None, **kwargs: Any
) -> pl.Expr | list[pl.Expr]:
    """Measure the fraction of total squared energy in one consecutive segment.

    Split the history as evenly as possible. Earlier segments receive one extra row when
    the division has a remainder. An all-zero history gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `num_segments` to a
        positive count and `segment_focus` to the zero-based segment index below
        that count.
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
    >>> df = pl.DataFrame({"value": [1, 2, 3, 4]})
    >>> feature = ts.energy_ratio_by_chunks("value", num_segments=2, segment_focus=0)
    >>> round(df.select(feature).item(), 4)
    0.1667
    """
    y = input_expr(x)

    def one(opts: Mapping[str, Any]) -> pl.Expr:
        args = {**kwargs, **opts}
        k = args["num_segments"]
        i = args["segment_focus"]
        if k <= 0 or i < 0 or i >= k:
            raise ValueError("segment_focus must be in [0, num_segments).")
        base = y.len() // k
        extra = y.len() % k
        start = base * i + pl.min_horizontal(extra, i)
        count = base + (extra > i).cast(pl.UInt32)
        expr = y.slice(start, count).pow(2).sum() / y.pow(2).sum()
        return expr.alias(feature_alias(x, "energy_ratio_by_chunks", **args))

    if param is None or isinstance(param, Mapping):
        return one(param or {})
    return [one(opts) for opts in param]


def first_location_of_maximum(x: Column) -> pl.Expr:
    """Locate the first occurrence of the maximum as a fraction of series length.

    Divide the zero-based position by the number of non-null observations. The first
    observation has location zero.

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
    >>> df = pl.DataFrame({"value": [1, 3, 3, 1]})
    >>> df.select(ts.first_location_of_maximum("value")).item()
    0.25
    """
    y = input_expr(x)
    return (y.arg_max() / y.len()).alias(feature_alias(x, "first_location_of_maximum"))


def first_location_of_minimum(x: Column) -> pl.Expr:
    """Locate the first occurrence of the minimum as a fraction of series length.

    Divide the zero-based position by the number of non-null observations. The first
    observation has location zero.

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
    >>> df = pl.DataFrame({"value": [3, 1, 1, 3]})
    >>> df.select(ts.first_location_of_minimum("value")).item()
    0.25
    """
    y = input_expr(x)
    return (y.arg_min() / y.len()).alias(feature_alias(x, "first_location_of_minimum"))


def index_mass_quantile(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
    """Find the relative position where cumulative absolute mass reaches a given fraction.

    Divide the first qualifying one-based position by the series length. The result is
    null when the total absolute mass is zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `q` to the desired
        fraction of total absolute mass between zero and one.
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
    >>> df = pl.DataFrame({"value": [-2, 1, -1, 2]})
    >>> df.select(ts.index_mass_quantile("value", q=0.5)).item()
    0.5
    """
    y = input_expr(x)

    def one(opts: Mapping[str, Any]) -> pl.Expr:
        args = {**kwargs, **opts}
        mass = y.abs()
        expr = pl.when(mass.sum() > 0).then(
            ((mass.cum_sum() / mass.sum() >= args["q"]).arg_true().first() + 1) / y.len()
        )
        return expr.alias(feature_alias(x, "index_mass_quantile", **args))

    if param is None or isinstance(param, Mapping):
        return one(param or {})
    return [one(opts) for opts in param]


def last_location_of_maximum(x: Column) -> pl.Expr:
    """Locate the last occurrence of the maximum as a fraction of series length.

    Divide the one-based position by the number of non-null observations. The final
    observation has location one.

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
    >>> df = pl.DataFrame({"value": [1, 3, 3, 1]})
    >>> df.select(ts.last_location_of_maximum("value")).item()
    0.75
    """
    y = input_expr(x)
    return (1 - y.reverse().arg_max() / y.len()).alias(feature_alias(x, "last_location_of_maximum"))


def last_location_of_minimum(x: Column) -> pl.Expr:
    """Locate the last occurrence of the minimum as a fraction of series length.

    Divide the one-based position by the number of non-null observations. The final
    observation has location one.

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
    >>> df = pl.DataFrame({"value": [3, 1, 1, 3]})
    >>> df.select(ts.last_location_of_minimum("value")).item()
    0.75
    """
    y = input_expr(x)
    return (1 - y.reverse().arg_min() / y.len()).alias(feature_alias(x, "last_location_of_minimum"))


def number_cwt_peaks(x: Column, n: int) -> pl.Expr:
    """Count peaks that persist across Mexican-hat wavelet scales.

    Link nearby maxima across scales and filter the resulting ridges by length and local
    signal strength. Histories shorter than three values give zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    n
        Largest integer wavelet scale, starting at one and capped at the series
        length.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 3, 1, 3, 1, 3, 1]})
    >>> df.select(ts.number_cwt_peaks("value", 2)).item()
    3.0
    """
    y = input_expr(x)
    return (numerical(y, "calculate", kind="number_cwt_peaks", params=json.dumps(dict(n=n)))).alias(
        feature_alias(x, "number_cwt_peaks", n=n)
    )


def number_peaks(x: Column, n: int) -> pl.Expr:
    """Count points strictly higher than their neighbors on both sides.

    Each candidate needs a complete neighborhood on both sides. A plateau contributes no
    peak.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    n
        Positive number of neighboring observations to check on each side.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> df.select(ts.number_peaks("value", 2)).item()
    1
    """
    y = input_expr(x)
    if n < 1:
        raise ValueError("number_peaks requires positive support n.")
    left = y.shift(1).rolling_max(n)
    right = y.reverse().shift(1).rolling_max(n).reverse()
    return ((y > left) & (y > right)).sum().alias(feature_alias(x, "number_peaks", n=n))
