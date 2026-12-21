"""Calculator collections and selection rules for historical features."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import product

import polars as pl

from ..features import Scope, history
from .changes import (
    absolute_sum_of_changes,
    change_quantiles,
    mean_abs_change,
    mean_change,
    mean_second_derivative_central,
)
from .complexity import (
    approximate_entropy,
    binned_entropy,
    cid_ce,
    lempel_ziv_complexity,
    permutation_entropy,
    query_similarity_count,
    sample_entropy,
)
from .counts import (
    count_above,
    count_above_mean,
    count_below,
    count_below_mean,
    longest_strike_above_mean,
    longest_strike_below_mean,
    number_crossing_m,
    range_count,
    value_count,
)
from .dependence import (
    agg_autocorrelation,
    ar_coefficient,
    augmented_dickey_fuller,
    autocorrelation,
    c3,
    partial_autocorrelation,
    time_reversal_asymmetry_statistic,
)
from .distribution import (
    benford_correlation,
    kurtosis,
    large_standard_deviation,
    ratio_beyond_r_sigma,
    skewness,
    symmetry_looking,
    variance_larger_than_standard_deviation,
)
from .expressions import Column, ParamValue
from .locations import (
    energy_ratio_by_chunks,
    first_location_of_maximum,
    first_location_of_minimum,
    index_mass_quantile,
    last_location_of_maximum,
    last_location_of_minimum,
    number_cwt_peaks,
    number_peaks,
)
from .repetition import (
    has_duplicate,
    has_duplicate_max,
    has_duplicate_min,
    percentage_of_reoccurring_datapoints_to_all_datapoints,
    percentage_of_reoccurring_values_to_all_values,
    ratio_value_number_to_time_series_length,
    sum_of_reoccurring_data_points,
    sum_of_reoccurring_values,
)
from .spectral import (
    cwt_coefficients,
    fft_aggregated,
    fft_coefficient,
    fourier_entropy,
    spkt_welch_density,
)
from .summary import (
    abs_energy,
    absolute_maximum,
    length,
    maximum,
    mean,
    mean_n_absolute_max,
    median,
    minimum,
    quantile,
    root_mean_square,
    standard_deviation,
    sum_values,
    variance,
    variation_coefficient,
)
from .trends import (
    agg_linear_trend,
    friedrich_coefficients,
    linear_trend,
    linear_trend_timewise,
    max_langevin_fixed_point,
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

    def add[V: ParamValue](
        calculator: Callable[[Column, Sequence[Mapping[str, V]]], pl.Expr | list[pl.Expr]],
        **grid: Sequence[V],
    ) -> None:
        params = [dict(zip(grid, values, strict=True)) for values in product(*grid.values())]
        expressions = calculator(x, params)
        assert isinstance(expressions, list)
        out.extend(expressions)

    for lag in (1, 2, 3):
        out.extend([time_reversal_asymmetry_statistic(x, lag), c3(x, lag)])
    out.extend([cid_ce(x, True), cid_ce(x, False)])
    add(symmetry_looking, r=[i * 0.05 for i in range(20)])
    out.extend(large_standard_deviation(x, i * 0.05) for i in range(1, 20))
    qs = [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]
    out.extend(quantile(x, q) for q in qs)
    out.extend(autocorrelation(x, k) for k in range(10))
    add(agg_autocorrelation, f_agg=("mean", "median", "var"), maxlag=[40])
    add(partial_autocorrelation, lag=range(10))
    out.extend(number_cwt_peaks(x, n) for n in (1, 5))
    out.extend(number_peaks(x, n) for n in (1, 3, 5, 10, 50))
    out.append(binned_entropy(x, 10))
    add(index_mass_quantile, q=qs)
    widths = (2, 5, 10, 20)
    add(cwt_coefficients, widths=[widths], coeff=range(15), w=widths)
    add(spkt_welch_density, coeff=(2, 5, 8))
    add(ar_coefficient, coeff=range(11), k=[10])
    out.extend(
        change_quantiles(x, lo / 5, hi / 5, ab, agg)
        for lo, hi, ab, agg in product(range(5), range(1, 6), (True, False), ("mean", "var"))
        if lo < hi
    )
    add(fft_coefficient, coeff=range(100), attr=("real", "imag", "abs", "angle"))
    add(fft_aggregated, aggtype=("centroid", "variance", "skew", "kurtosis"))
    out.extend(value_count(x, v) for v in (0, 1, -1))
    out.extend(range_count(x, lo, hi) for lo, hi in ((-1, 1), (-1e12, 0), (0, 1e12)))
    add(friedrich_coefficients, coeff=range(4), m=[3], r=[30])
    out.append(max_langevin_fixed_point(x, 30, 3))
    attrs = ("rvalue", "slope", "intercept", "stderr")
    add(linear_trend, attr=("pvalue", *attrs))
    add(linear_trend_timewise, attr=("pvalue", *attrs))
    add(agg_linear_trend, attr=attrs, chunk_len=(5, 10, 50), f_agg=("max", "min", "mean", "var"))
    add(augmented_dickey_fuller, attr=("teststat", "pvalue", "usedlag"))
    out.extend(number_crossing_m(x, m) for m in (-1, 0, 1))
    add(energy_ratio_by_chunks, num_segments=[10], segment_focus=range(10))
    out.extend(ratio_beyond_r_sigma(x, r) for r in (0.5, 1, 1.5, 2, 2.5, 3, 5, 6, 7, 10))
    out.extend([count_above(x, 0), count_below(x, 0)])
    out.extend(mean_n_absolute_max(x, n) for n in (3, 5, 7))
    for bins in (2, 3, 5, 10, 100):
        out.extend([lempel_ziv_complexity(x, bins), fourier_entropy(x, bins)])
    out.extend(permutation_entropy(x, 1, d) for d in range(3, 8))
    add(query_similarity_count, query=[None], threshold=[0.0])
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
