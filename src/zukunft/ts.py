"""Time-series calculators with tsfresh names and Polars expression inputs.

Each reduction ignores nulls, including the leading nulls of a lag. A single
parameter mapping produces one expression. A list of mappings produces a list.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

import polars as pl

from ._expressions import numerical
from .features import Scope, history

Column = str | pl.Expr
Params = Mapping[str, Any] | Sequence[Mapping[str, Any]] | None


def _input(x: Column) -> pl.Expr:
    return (pl.col(x) if isinstance(x, str) else x).cast(pl.Float64).drop_nulls()


def _alias(x: Column, name: str, **params: Any) -> str:
    base = x if isinstance(x, str) else x.meta.output_name()
    return f"{base}__{name}" + "".join(f"__{k}_{v}" for k, v in sorted(params.items()))


def _kernel(x: Column, name: str, params: Params, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
    def one(opts: Mapping[str, Any]) -> pl.Expr:
        args = {**kwargs, **opts}
        y = _input(x)
        if name == "symmetry_looking":
            expr = (y.mean() - y.median()).abs() < args["r"] * (y.max() - y.min())
        elif name == "index_mass_quantile":
            mass = y.abs()
            expr = pl.when(mass.sum() > 0).then(
                ((mass.cum_sum() / mass.sum() >= args["q"]).arg_true().first() + 1) / y.len()
            )
        elif name == "energy_ratio_by_chunks":
            k = args["num_segments"]
            i = args["segment_focus"]
            if k <= 0 or i < 0 or i >= k:
                raise ValueError("segment_focus must be in [0, num_segments).")
            base = y.len() // k
            extra = y.len() % k
            start = base * i + pl.min_horizontal(extra, i)
            count = base + (extra > i).cast(pl.UInt32)
            expr = y.slice(start, count).pow(2).sum() / y.pow(2).sum()
        else:
            expr = numerical(y, "calculate", kind=name, params=json.dumps(args))
        return expr.alias(_alias(x, name, **args))

    if params is None or isinstance(params, Mapping):
        return one(params or {})
    return [one(opts) for opts in params]


def _strike(test: pl.Expr) -> pl.Expr:
    runs = test.rle()
    return runs.struct.field("len").filter(runs.struct.field("value")).max().fill_null(0)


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


def _peaks(y: pl.Expr, n: int) -> pl.Expr:
    if n < 1:
        raise ValueError("number_peaks requires positive support n.")
    return (
        (y > y.shift(1).rolling_max(n)) & (y > y.reverse().shift(1).rolling_max(n).reverse())
    ).sum()


__all__ = [
    "abs_energy",
    "absolute_maximum",
    "absolute_sum_of_changes",
    "agg_autocorrelation",
    "agg_linear_trend",
    "approximate_entropy",
    "ar_coefficient",
    "augmented_dickey_fuller",
    "autocorrelation",
    "benford_correlation",
    "binned_entropy",
    "c3",
    "change_quantiles",
    "cid_ce",
    "count_above",
    "count_above_mean",
    "count_below",
    "count_below_mean",
    "cwt_coefficients",
    "energy_ratio_by_chunks",
    "fft_aggregated",
    "fft_coefficient",
    "first_location_of_maximum",
    "first_location_of_minimum",
    "fourier_entropy",
    "friedrich_coefficients",
    "has_duplicate",
    "has_duplicate_max",
    "has_duplicate_min",
    "index_mass_quantile",
    "kurtosis",
    "large_standard_deviation",
    "last_location_of_maximum",
    "last_location_of_minimum",
    "lempel_ziv_complexity",
    "length",
    "linear_trend",
    "linear_trend_timewise",
    "longest_strike_above_mean",
    "longest_strike_below_mean",
    "matrix_profile",
    "max_langevin_fixed_point",
    "maximum",
    "mean",
    "mean_abs_change",
    "mean_change",
    "mean_n_absolute_max",
    "mean_second_derivative_central",
    "median",
    "minimum",
    "number_crossing_m",
    "number_cwt_peaks",
    "number_peaks",
    "partial_autocorrelation",
    "percentage_of_reoccurring_datapoints_to_all_datapoints",
    "percentage_of_reoccurring_values_to_all_values",
    "permutation_entropy",
    "quantile",
    "query_similarity_count",
    "range_count",
    "ratio_beyond_r_sigma",
    "ratio_value_number_to_time_series_length",
    "root_mean_square",
    "sample_entropy",
    "skewness",
    "spkt_welch_density",
    "standard_deviation",
    "sum_of_reoccurring_data_points",
    "sum_of_reoccurring_values",
    "sum_values",
    "symmetry_looking",
    "time_reversal_asymmetry_statistic",
    "value_count",
    "variance",
    "variance_larger_than_standard_deviation",
    "variation_coefficient",
    "minimal",
    "efficient",
    "comprehensive",
    "relevant",
]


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
    y = _input(x)
    return (y.pow(2).sum()).alias(_alias(x, "abs_energy"))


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
    y = _input(x)
    return (y.abs().max()).alias(_alias(x, "absolute_maximum"))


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


def agg_autocorrelation(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
    """Summarize autocorrelations across positive lags.

    Compute each covariance over the overlapping pairs and scale it by the full
    population variance. With no available lags the result is NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `maxlag` to the largest
        positive lag. The series length minus one caps the search. Choose the
        reduction with `f_agg`. Options include `mean`, `median`, `min`, `max`,
        `var`, `std`, `25%` and `75%`.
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
    >>> feature = ts.agg_autocorrelation("value", maxlag=3, f_agg="mean")
    >>> round(df.select(feature).item(), 4)
    0.2896
    """
    return _kernel(x, "agg_autocorrelation", param, **kwargs)


def agg_linear_trend(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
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
    return _kernel(x, "agg_linear_trend", param, **kwargs)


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
    y = _input(x)
    return (
        numerical(y, "calculate", kind="approximate_entropy", params=json.dumps(dict(m=m, r=r)))
    ).alias(_alias(x, "approximate_entropy", m=m, r=r))


def ar_coefficient(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
    """Extract one coefficient from a least-squares autoregression.

    The design includes an intercept and all lags from one through the chosen order. A
    singular system or unavailable coefficient gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `k` to the model order
        and `coeff` to zero for the intercept or to a lag from one through `k`.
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
    >>> round(df.select(ts.ar_coefficient("value", k=2, coeff=1)).item(), 4)
    0.0129
    """
    return _kernel(x, "ar_coefficient", param, **kwargs)


def augmented_dickey_fuller(
    x: Column, param: Params = None, **kwargs: Any
) -> pl.Expr | list[pl.Expr]:
    """Run an augmented Dickey–Fuller unit-root test with an intercept.

    Lag selection compares regressions on a common sample and refits the winning order.
    The p-value uses the MacKinnon approximation. Constant series and histories shorter
    than four observations give NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `attr` to `teststat`,
        `pvalue` or `usedlag`. Choose `autolag='AIC'` (default) or `autolag='BIC'`
        for lag selection.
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
    >>> feature = ts.augmented_dickey_fuller("value", attr="teststat", autolag="AIC")
    >>> round(df.select(feature).item(), 4)
    -4.5649
    """
    return _kernel(x, "augmented_dickey_fuller", param, **kwargs)


def autocorrelation(x: Column, lag: int) -> pl.Expr:
    """Measure correlation between observations separated by a fixed lag.

    Center both values at the full-series mean, average their products over overlapping
    pairs and divide by the population variance. Constant series give NaN and a lag with
    no overlapping pairs gives null.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    lag
        Separation between observations in rows after dropping nulls.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 2, 1]})
    >>> round(df.select(ts.autocorrelation("value", lag=1)).item(), 4)
    0.0714
    """
    y = _input(x)
    return (((y - y.mean()) * (y.shift(lag) - y.mean())).mean() / y.var(ddof=0)).alias(
        _alias(x, "autocorrelation", lag=lag)
    )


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
    y = _input(x)
    return (numerical(y, "calculate", kind="benford_correlation", params="{}")).alias(
        _alias(x, "benford_correlation")
    )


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
    y = _input(x)
    return (
        numerical(y, "calculate", kind="binned_entropy", params=json.dumps(dict(max_bins=max_bins)))
    ).alias(_alias(x, "binned_entropy", max_bins=max_bins))


def c3(x: Column, lag: int) -> pl.Expr:
    """Average products of three observations spaced one lag apart.

    Multiply the current value by its values one and two lags earlier. With no complete
    triplet the result is zero.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    lag
        Separation between observations in rows after dropping nulls.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 4]})
    >>> df.select(ts.c3("value", lag=1)).item()
    15.0
    """
    y = _input(x)
    return ((y * y.shift(lag) * y.shift(2 * lag)).mean().fill_null(0.0)).alias(
        _alias(x, "c3", lag=lag)
    )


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
    y = _input(x)
    return (
        (y.diff().pow(2).sum().sqrt() / y.std(ddof=0)).fill_nan(0.0)
        if normalize
        else y.diff().pow(2).sum().sqrt()
    ).alias(_alias(x, "cid_ce", normalize=normalize))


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
    y = _input(x)
    return ((y >= t).mean()).alias(_alias(x, "count_above", t=t))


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
    y = _input(x)
    return ((y > y.mean()).sum()).alias(_alias(x, "count_above_mean"))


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
    y = _input(x)
    return ((y <= t).mean()).alias(_alias(x, "count_below", t=t))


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
    y = _input(x)
    return ((y < y.mean()).sum()).alias(_alias(x, "count_below_mean"))


def cwt_coefficients(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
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
    return _kernel(x, "cwt_coefficients", param, **kwargs)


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
    return _kernel(x, "energy_ratio_by_chunks", param, **kwargs)


def fft_aggregated(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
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
    return _kernel(x, "fft_aggregated", param, **kwargs)


def fft_coefficient(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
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
    return _kernel(x, "fft_coefficient", param, **kwargs)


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
    y = _input(x)
    return (y.arg_max() / y.len()).alias(_alias(x, "first_location_of_maximum"))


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
    y = _input(x)
    return (y.arg_min() / y.len()).alias(_alias(x, "first_location_of_minimum"))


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
    y = _input(x)
    return (
        numerical(y, "calculate", kind="fourier_entropy", params=json.dumps(dict(bins=bins)))
    ).alias(_alias(x, "fourier_entropy", bins=bins))


def friedrich_coefficients(
    x: Column, param: Params = None, **kwargs: Any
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
    return _kernel(x, "friedrich_coefficients", param, **kwargs)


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
    y = _input(x)
    return (y.n_unique() != y.len()).alias(_alias(x, "has_duplicate"))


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
    y = _input(x)
    return ((y == y.max()).sum() > 1).alias(_alias(x, "has_duplicate_max"))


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
    y = _input(x)
    return ((y == y.min()).sum() > 1).alias(_alias(x, "has_duplicate_min"))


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
    return _kernel(x, "index_mass_quantile", param, **kwargs)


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
    y = _input(x)
    return (y.kurtosis(fisher=True, bias=False)).alias(_alias(x, "kurtosis"))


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
    y = _input(x)
    return (y.std(ddof=0) > r * (y.max() - y.min())).alias(
        _alias(x, "large_standard_deviation", r=r)
    )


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
    y = _input(x)
    return (1 - y.reverse().arg_max() / y.len()).alias(_alias(x, "last_location_of_maximum"))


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
    y = _input(x)
    return (1 - y.reverse().arg_min() / y.len()).alias(_alias(x, "last_location_of_minimum"))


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
    y = _input(x)
    return (
        numerical(y, "calculate", kind="lempel_ziv_complexity", params=json.dumps(dict(bins=bins)))
    ).alias(_alias(x, "lempel_ziv_complexity", bins=bins))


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
    y = _input(x)
    return (y.len()).alias(_alias(x, "length"))


def linear_trend(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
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
    return _kernel(x, "linear_trend", param, **kwargs)


def linear_trend_timewise(
    x: Column, param: Params = None, **kwargs: Any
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
    return _kernel(x, "linear_trend_timewise", param, **kwargs)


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
    y = _input(x)
    return (_strike(y > y.mean())).alias(_alias(x, "longest_strike_above_mean"))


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
    y = _input(x)
    return (_strike(y < y.mean())).alias(_alias(x, "longest_strike_below_mean"))


def matrix_profile(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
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
    return _kernel(x, "matrix_profile", param, **kwargs)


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
    y = _input(x)
    return (
        numerical(
            y, "calculate", kind="max_langevin_fixed_point", params=json.dumps(dict(r=r, m=m))
        )
    ).alias(_alias(x, "max_langevin_fixed_point", r=r, m=m))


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
    y = _input(x)
    return (y.max()).alias(_alias(x, "maximum"))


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
    y = _input(x)
    return (y.mean()).alias(_alias(x, "mean"))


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
    y = _input(x)
    return (
        pl.when(y.len() >= number_of_maxima).then(y.abs().top_k(number_of_maxima).mean())
    ).alias(_alias(x, "mean_n_absolute_max", number_of_maxima=number_of_maxima))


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
    y = _input(x)
    return (y.median()).alias(_alias(x, "median"))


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
    y = _input(x)
    return (y.min()).alias(_alias(x, "minimum"))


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
    y = _input(x)
    return (((y > m) != (y.shift(1) > m)).sum()).alias(_alias(x, "number_crossing_m", m=m))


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
    y = _input(x)
    return (numerical(y, "calculate", kind="number_cwt_peaks", params=json.dumps(dict(n=n)))).alias(
        _alias(x, "number_cwt_peaks", n=n)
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
    y = _input(x)
    return (_peaks(y, n)).alias(_alias(x, "number_peaks", n=n))


def partial_autocorrelation(
    x: Column, param: Params = None, **kwargs: Any
) -> pl.Expr | list[pl.Expr]:
    """Estimate the correlation at a lag after accounting for shorter lags.

    Solve the Yule–Walker equations using adjusted autocorrelations. A singular system,
    a zero lag or a lag above half the series length rounded down minus one gives NaN.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    param
        One settings mapping or a sequence of mappings. Set `lag` to a positive
        number of observation steps.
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
    >>> round(df.select(ts.partial_autocorrelation("value", lag=1)).item(), 4)
    0.0714
    """
    return _kernel(x, "partial_autocorrelation", param, **kwargs)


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
    y = _input(x)
    return (y.is_duplicated().mean()).alias(
        _alias(x, "percentage_of_reoccurring_datapoints_to_all_datapoints")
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
    y = _input(x)
    return (y.filter(y.is_duplicated()).n_unique() / y.n_unique()).alias(
        _alias(x, "percentage_of_reoccurring_values_to_all_values")
    )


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
    y = _input(x)
    return (
        numerical(
            y,
            "calculate",
            kind="permutation_entropy",
            params=json.dumps(dict(tau=tau, dimension=dimension)),
        )
    ).alias(_alias(x, "permutation_entropy", tau=tau, dimension=dimension))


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
    y = _input(x)
    return (y.quantile(q, interpolation="linear")).alias(_alias(x, "quantile", q=q))


def query_similarity_count(
    x: Column, param: Params = None, **kwargs: Any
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
    return _kernel(x, "query_similarity_count", param, **kwargs)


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
    y = _input(x)
    return (y.is_between(min, max, closed="left").sum()).alias(
        _alias(x, "range_count", min=min, max=max)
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
    y = _input(x)
    return (((y - y.mean()).abs() > r * y.std(ddof=0)).mean()).alias(
        _alias(x, "ratio_beyond_r_sigma", r=r)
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
    y = _input(x)
    return (y.n_unique() / y.len()).alias(_alias(x, "ratio_value_number_to_time_series_length"))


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
    y = _input(x)
    return (y.pow(2).mean().sqrt()).alias(_alias(x, "root_mean_square"))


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
    y = _input(x)
    return (numerical(y, "sample_entropy")).alias(_alias(x, "sample_entropy"))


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
    y = _input(x)
    return (y.skew(bias=False)).alias(_alias(x, "skewness"))


def spkt_welch_density(x: Column, param: Params = None, **kwargs: Any) -> pl.Expr | list[pl.Expr]:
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
    return _kernel(x, "spkt_welch_density", param, **kwargs)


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
    y = _input(x)
    return (y.std(ddof=0)).alias(_alias(x, "standard_deviation"))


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
    y = _input(x)
    return (y.filter(y.is_duplicated()).sum()).alias(_alias(x, "sum_of_reoccurring_data_points"))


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
    y = _input(x)
    return (y.filter(y.is_duplicated()).unique().sum()).alias(
        _alias(x, "sum_of_reoccurring_values")
    )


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
    y = _input(x)
    return (y.sum()).alias(_alias(x, "sum_values"))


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
    return _kernel(x, "symmetry_looking", param, **kwargs)


def time_reversal_asymmetry_statistic(x: Column, lag: int) -> pl.Expr:
    """Measure time asymmetry using three observations spaced one lag apart.

    For each ordered triple a, b, c, average the quantity b times the difference c
    squared minus a squared. Return zero if no complete triple exists.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.
    lag
        Separation between observations in rows after dropping nulls.

    Returns
    -------
    pl.Expr
        A named scalar reduction for each input group.

    Examples
    --------
    >>> import polars as pl
    >>> from zukunft import ts
    >>> df = pl.DataFrame({"value": [1, 2, 3, 4]})
    >>> df.select(ts.time_reversal_asymmetry_statistic("value", lag=1)).item()
    26.0
    """
    y = _input(x)
    return ((y.shift(lag) * (y.pow(2) - y.shift(2 * lag).pow(2))).mean().fill_null(0.0)).alias(
        _alias(x, "time_reversal_asymmetry_statistic", lag=lag)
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
    y = _input(x)
    return ((y == value).sum()).alias(_alias(x, "value_count", value=value))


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
    y = _input(x)
    return (y.var(ddof=0)).alias(_alias(x, "variance"))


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
    y = _input(x)
    return (y.var(ddof=0) > y.std(ddof=0)).alias(
        _alias(x, "variance_larger_than_standard_deviation")
    )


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
    y = _input(x)
    return (pl.when(y.mean() != 0).then(y.std(ddof=0) / y.mean())).alias(
        _alias(x, "variation_coefficient")
    )


_BASE = (
    absolute_maximum,
    abs_energy,
    sum_values,
    mean,
    median,
    length,
    variance,
    standard_deviation,
    variation_coefficient,
    skewness,
    kurtosis,
    root_mean_square,
    maximum,
    minimum,
    variance_larger_than_standard_deviation,
    has_duplicate,
    has_duplicate_min,
    has_duplicate_max,
    absolute_sum_of_changes,
    mean_abs_change,
    mean_change,
    mean_second_derivative_central,
    count_above_mean,
    count_below_mean,
    longest_strike_above_mean,
    longest_strike_below_mean,
    first_location_of_minimum,
    first_location_of_maximum,
    last_location_of_minimum,
    last_location_of_maximum,
    percentage_of_reoccurring_datapoints_to_all_datapoints,
    percentage_of_reoccurring_values_to_all_values,
    sum_of_reoccurring_values,
    sum_of_reoccurring_data_points,
    ratio_value_number_to_time_series_length,
    sample_entropy,
    benford_correlation,
)


def minimal(x: Column) -> list[pl.Expr]:
    """Build ten reductions for location, scale, size and extremes.

    Return the sum, median, mean, count, population standard deviation and variance,
    root mean square, maximum, absolute maximum and minimum in that order.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.

    Returns
    -------
    list[pl.Expr]
        Named reductions ready for a Polars aggregation or a history feature.

    Examples
    --------
    >>> from zukunft import ts
    >>> len(ts.minimal("y"))
    10
    """
    return [
        fn(x)
        for fn in (
            sum_values,
            median,
            mean,
            length,
            standard_deviation,
            variance,
            root_mean_square,
            maximum,
            absolute_maximum,
            minimum,
        )
    ]


def efficient(x: Column) -> list[pl.Expr]:
    """Build the preset of 784 time-series summaries and parameter combinations.

    The preset covers distribution, trend, dependence, shape and frequency summaries. It
    omits sample and approximate entropy. Use a smaller subset when window length or
    feature count limits memory.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.

    Returns
    -------
    list[pl.Expr]
        Named reductions ready for a Polars aggregation or a history feature.

    Examples
    --------
    >>> from zukunft import ts
    >>> len(ts.efficient("y"))
    784
    """
    out = [fn(x) for fn in _BASE if fn is not sample_entropy]

    def add(name: str, **grid: Any) -> None:
        for values in product(*grid.values()):
            expr = _kernel(x, name, dict(zip(grid, values, strict=True)))
            assert isinstance(expr, pl.Expr)
            out.append(expr)

    for lag in (1, 2, 3):
        out.extend([time_reversal_asymmetry_statistic(x, lag), c3(x, lag)])
    out.extend([cid_ce(x, True), cid_ce(x, False)])
    add("symmetry_looking", r=[i * 0.05 for i in range(20)])
    out.extend(large_standard_deviation(x, i * 0.05) for i in range(1, 20))
    qs = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
    out.extend(quantile(x, q) for q in qs)
    out.extend(autocorrelation(x, k) for k in range(10))
    add("agg_autocorrelation", f_agg=("mean", "median", "var"), maxlag=[40])
    add("partial_autocorrelation", lag=range(10))
    out.extend(number_cwt_peaks(x, n) for n in (1, 5))
    out.extend(number_peaks(x, n) for n in (1, 3, 5, 10, 50))
    out.append(binned_entropy(x, 10))
    add("index_mass_quantile", q=qs)
    widths = (2, 5, 10, 20)
    add("cwt_coefficients", widths=[widths], coeff=range(15), w=widths)
    add("spkt_welch_density", coeff=(2, 5, 8))
    add("ar_coefficient", coeff=range(11), k=[10])
    out.extend(
        change_quantiles(x, lo / 5, hi / 5, ab, agg)
        for lo, hi, ab, agg in product(range(5), range(1, 6), (True, False), ("mean", "var"))
        if lo < hi
    )
    add("fft_coefficient", coeff=range(100), attr=("real", "imag", "abs", "angle"))
    add("fft_aggregated", aggtype=("centroid", "variance", "skew", "kurtosis"))
    out.extend(value_count(x, v) for v in (0, 1, -1))
    out.extend(range_count(x, lo, hi) for lo, hi in ((-1, 1), (-1e12, 0), (0, 1e12)))
    add("friedrich_coefficients", coeff=range(4), m=[3], r=[30])
    out.append(max_langevin_fixed_point(x, 30, 3))
    attrs = ("rvalue", "slope", "intercept", "stderr")
    for kind in ("linear_trend", "linear_trend_timewise"):
        add(kind, attr=("pvalue", *attrs))
    add("agg_linear_trend", attr=attrs, chunk_len=(5, 10, 50), f_agg=("max", "min", "mean", "var"))
    add("augmented_dickey_fuller", attr=("teststat", "pvalue", "usedlag"))
    out.extend(number_crossing_m(x, m) for m in (-1, 0, 1))
    add("energy_ratio_by_chunks", num_segments=[10], segment_focus=range(10))
    out.extend(ratio_beyond_r_sigma(x, r) for r in (0.5, 1, 1.5, 2, 2.5, 3, 5, 6, 7, 10))
    out.extend([count_above(x, 0), count_below(x, 0)])
    out.extend(mean_n_absolute_max(x, n) for n in (3, 5, 7))
    for bins in (2, 3, 5, 10, 100):
        out.extend([lempel_ziv_complexity(x, bins), fourier_entropy(x, bins)])
    out.extend(permutation_entropy(x, 1, d) for d in range(3, 8))
    add("query_similarity_count", query=[None], threshold=[0.0])
    return out


def comprehensive(x: Column) -> list[pl.Expr]:
    """Extend the efficient preset with six entropy calculations.

    Add sample entropy and approximate entropy for pattern length two at tolerances 0.1,
    0.3, 0.5, 0.7 and 0.9. Pairwise pattern comparisons can take quadratic time.

    Parameters
    ----------
    x
        Numeric column name or expression in time order. Nulls are dropped.

    Returns
    -------
    list[pl.Expr]
        Named reductions ready for a Polars aggregation or a history feature.

    Examples
    --------
    >>> from zukunft import ts
    >>> len(ts.comprehensive("y"))
    790
    """
    return [
        *efficient(x),
        sample_entropy(x),
        *(approximate_entropy(x, 2, r) for r in (0.1, 0.3, 0.5, 0.7, 0.9)),
    ]


def relevant(features: Sequence[pl.Expr], fdr: float = 0.05) -> Scope:
    """Select historical reductions by significance tests within each tabular training fold.

    Test each feature against the target using Fisher's exact test, a two-sample
    Kolmogorov–Smirnov test, Mann–Whitney U or Kendall's tau according to which
    variables are binary. Apply the Benjamini–Yekutieli correction within each false
    discovery rate group. Constant candidates get a p-value of one.

    Parameters
    ----------
    features
        Named Polars reductions, typically built on lagged target or observed
        columns.
    fdr
        Target false discovery rate strictly between zero and one. Keep candidates
        with adjusted p-values at or below this threshold.

    Returns
    -------
    Scope
        Historical reductions with a selection rule applied during tabular training.

    Examples
    --------
    >>> from zukunft import lag, ts
    >>> selected = ts.relevant(ts.minimal(lag("y", 1)), fdr=0.05)
    """
    if not 0 < fdr < 1:
        raise ValueError("relevant requires fdr strictly between 0 and 1.")
    return history(features).replace(fdr=fdr)
