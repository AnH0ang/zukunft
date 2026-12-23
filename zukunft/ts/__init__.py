"""Time-series calculators with tsfresh names and Polars expression inputs.

Each reduction ignores nulls, including the leading nulls of a lag. A single
parameter mapping produces one expression. A list of mappings produces a list.
"""

from . import changes as changes
from . import complexity as complexity
from . import counts as counts
from . import dependence as dependence
from . import distribution as distribution
from . import expressions as expressions
from . import locations as locations
from . import presets as presets
from . import repetition as repetition
from . import spectral as spectral
from . import summary as summary
from . import trends as trends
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
    matrix_profile,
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
    box_pierce,
    c3,
    kpss,
    ljung_box,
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
from .expressions import Column as Column
from .expressions import Params as Params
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
from .presets import comprehensive, efficient, minimal, relevant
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
    "box_pierce",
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
    "kpss",
    "kurtosis",
    "large_standard_deviation",
    "last_location_of_maximum",
    "last_location_of_minimum",
    "lempel_ziv_complexity",
    "length",
    "linear_trend",
    "linear_trend_timewise",
    "ljung_box",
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
