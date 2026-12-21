"""Wavelet, Fourier and spectral density features."""

from __future__ import annotations

import json
from collections.abc import Sequence

import polars as pl

from ..base.expressions import numerical
from .expressions import Column, Params, feature_alias, input_expr, kernel_expr


def cwt_coefficients(
    x: Column, param: Params[int | Sequence[int]] = None, **kwargs: int | Sequence[int]
) -> pl.Expr | list[pl.Expr]:
    """Extract a Mexican-hat wavelet coefficient at a given scale and position.

    The transform uses an integrated wavelet and a finite-difference convolution. A
    position outside the series gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Use `w` for the positive
        scale and `coeff` for the zero-based time position. The optional tsfresh
        `widths` grid is included in the output name. Only `w` selects the computed
        scale.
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
    >>> round(df.select(ts.cwt_coefficients("value", w=2, coeff=2)).item(), 4)
    3.1677
    """
    return kernel_expr(x, "cwt_coefficients", param, **kwargs)


def fft_aggregated(x: Column, param: Params[str] = None, **kwargs: str) -> pl.Expr | list[pl.Expr]:
    """Summarize the frequency indices weighted by Fourier magnitude.

    Include the zero-frequency bin of the one-sided spectrum. Spectral kurtosis
    is the fourth central moment divided by the squared variance. Skewness
    and kurtosis give NaN if the weighted variance is below 0.5.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `aggtype` to `centroid`,
        `variance`, `skew` or `kurtosis`.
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
    >>> round(df.select(ts.fft_aggregated("value", aggtype="centroid")).item(), 4)
    0.2818
    """
    return kernel_expr(x, "fft_aggregated", param, **kwargs)


def fft_coefficient(
    x: Column, param: Params[int | str] = None, **kwargs: int | str
) -> pl.Expr | list[pl.Expr]:
    """Extract a component of one discrete Fourier coefficient.

    The transform uses the one-sided spectrum without amplitude normalization. Bin zero
    contains the sum. Bins above half the series length give NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `coeff` to a zero-based
        frequency bin and `attr` to `real`, `imag`, `abs` or `angle`. The angle is
        in degrees.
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
    >>> df.select(ts.fft_coefficient("value", coeff=0, attr="real")).item()
    10.0
    >>> parts = [{"attr": "real"}, {"attr": "imag"}]
    >>> df.select(ts.fft_coefficient("value", parts, coeff=0)).row(0)
    (10.0, 0.0)
    """
    return kernel_expr(x, "fft_coefficient", param, **kwargs)


def fourier_entropy(x: Column, bins: int) -> pl.Expr:
    """Calculate the histogram entropy of Welch spectral density estimates.

    Remove each segment mean and apply a Hann window using at most 256 observations per
    segment. The entropy uses natural logarithms.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    bins
        Number of equal-width bins across spectral density values.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> round(df.select(ts.fourier_entropy("value", 2)).item(), 4)
    0.6365
    """
    y = input_expr(x)
    return (
        numerical(y, "calculate", kind="fourier_entropy", params=json.dumps(dict(bins=bins)))
    ).alias(feature_alias(x, "fourier_entropy", bins=bins))


def spkt_welch_density(
    x: Column, param: Params[int] = None, **kwargs: int
) -> pl.Expr | list[pl.Expr]:
    """Extract one frequency bin from the one-sided Welch power spectral density.

    Subtract segment means and apply a Hann window to segments of up to 256 values with
    half overlap. A bin outside the spectrum gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `coeff` to the
        zero-based frequency bin. Bin zero represents zero frequency.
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
    >>> round(df.select(ts.spkt_welch_density("value", coeff=1)).item(), 4)
    2.0532
    """
    return kernel_expr(x, "spkt_welch_density", param, **kwargs)
