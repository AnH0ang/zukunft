//! Exact reductions on short signals, from repeated motifs to individual impulses.
use serde_json::{json, Value};
use zukunft_core::{calculators::Calculator, numerics};

const CYCLE: [f64; 9] = [1., 2., 3., 1., 2., 3., 1., 2., 3.];
const CONSTANT: [f64; 12] = [1.; 12];

fn sine() -> Vec<f64> {
    [0., 1., 0., -1.].repeat(16)
}

fn pulse() -> [f64; 64] {
    let mut y = [0.; 64];
    y[32] = 1.;
    y[33] = 0.4;
    y
}

fn trend() -> [f64; 60] {
    std::array::from_fn(|t| 1. + 2. * t as f64)
}

fn chirp() -> [f64; 60] {
    std::array::from_fn(|t| ((t * t + 7 * t) as f64).sin())
}

fn feature(y: &[f64], kind: &str, params: Value) -> f64 {
    Calculator {
        kind: kind.into(),
        params: params.to_string(),
    }
    .value(y)
}

#[track_caller]
fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() < 1e-8,
        "{label} returned {actual}, expected {expected}"
    );
}

#[test]
fn equally_populated_bins_have_maximum_entropy() {
    let entropy = feature(&CYCLE, "binned_entropy", json!({"max_bins": 3}));

    assert_close(entropy, 3f64.ln(), "entropy");
}

#[test]
fn a_scaled_query_matches_every_cycle() {
    let query = json!({"query": [3, 6, 9], "threshold": 1e-8});

    let matches = feature(&CYCLE, "query_similarity_count", query);

    assert_close(matches, 3., "matches");
}

#[test]
fn repeated_windows_have_zero_profile_distance() {
    let median = feature(
        &CYCLE,
        "matrix_profile",
        json!({"m": 3, "feature": "median"}),
    );

    assert_close(median, 0., "median distance");
}

#[test]
fn period_detection_requires_enough_cycles() {
    assert_eq!(numerics::period(&CYCLE.repeat(4)), 3);
    assert_eq!(numerics::period(&CYCLE[..4]), 1);
}

#[test]
fn constant_series_has_a_single_pattern() {
    for (name, params, expected) in [
        ("approximate_entropy", json!({"m": 2, "r": 0.2}), 0.),
        ("permutation_entropy", json!({"dimension": 3, "tau": 2}), 0.),
        ("lempel_ziv_complexity", json!({"bins": 2}), 4. / 12.),
    ] {
        assert_close(feature(&CONSTANT, name, params), expected, name);
    }
}

#[test]
fn sample_entropy_counts_all_pairs_of_equal_windows() {
    // Twelve values yield 55 pairs of length-two windows and 45 of length three.
    let entropy = numerics::sample_entropy(&CONSTANT);

    assert_close(entropy, -(45f64 / 55.).ln(), "sample entropy");
}

#[test]
fn a_constant_series_has_zero_lag_one_correlation() {
    assert_eq!(numerics::autocorrelation(&CONSTANT, 1), 0.);
}

#[test]
fn alternating_errors_have_known_serial_correlation_and_partial_sums() {
    let errors = [-1., 1., -1., 1.];
    // The lag-one autocorrelation is -3/4. The running sums are -1, 0, -1, 0.
    for (name, settings, expected) in [
        ("ljung_box", json!({"lag": 1}), 4.5),
        ("box_pierce", json!({"lag": 1}), 2.25),
        ("kpss", json!({"nlags": 0}), 0.125),
    ] {
        assert_close(feature(&errors, name, settings), expected, name);
    }
}

#[test]
fn fft_recovers_sine_amplitude_and_phase() {
    let y = sine();

    for (attr, expected) in [("real", 0.), ("imag", -32.), ("angle", -90.), ("abs", 32.)] {
        let value = feature(&y, "fft_coefficient", json!({"coeff": 16, "attr": attr}));
        assert_close(value, expected, attr);
    }
}

#[test]
fn a_single_frequency_has_a_centroid_but_no_kurtosis() {
    let y = sine();
    let centroid = feature(&y, "fft_aggregated", json!({"aggtype": "centroid"}));
    let kurtosis = feature(&y, "fft_aggregated", json!({"aggtype": "kurtosis"}));

    assert_close(centroid, 16., "centroid");
    assert!(kurtosis.is_nan());
}

#[test]
fn an_impulse_has_a_flat_spectrum() {
    let y = [1., 0., 0., 0., 0., 0., 0., 0.];

    let kurtosis = feature(&y, "fft_aggregated", json!({"aggtype": "kurtosis"}));

    // The five equal bins have variance 2 and fourth central moment 34/5.
    assert_close(kurtosis, 1.7, "kurtosis");
}

#[test]
fn welch_density_peaks_at_the_sine_frequency() {
    let y = sine();
    let density = |bin| feature(&y, "spkt_welch_density", json!({"coeff": bin}));

    let peak = density(16);

    assert!(peak > density(15));
    assert!(peak > density(17));
    assert!(feature(&y, "fourier_entropy", json!({"bins": 5})) > 0.);
}

#[test]
fn wavelet_response_locates_the_pulse() {
    let y = pulse();
    let coefficient = |i| feature(&y, "cwt_coefficients", json!({"w": 2, "coeff": i}));

    assert!(coefficient(32) > coefficient(24));
    assert!(feature(&y, "number_cwt_peaks", json!({"n": 8})) >= 1.);
}

#[test]
fn spectral_moments_are_finite_for_a_two_sample_pulse() {
    for moment in ["variance", "skew", "kurtosis"] {
        let value = feature(&pulse(), "fft_aggregated", json!({"aggtype": moment}));
        assert!(value.is_finite(), "{moment} was {value}");
    }
}

#[test]
fn linear_regression_recovers_the_exact_line() {
    let y = trend();

    for (attr, expected) in [
        ("slope", 2.),
        ("intercept", 1.),
        ("rvalue", 1.),
        ("stderr", 0.),
        ("pvalue", 0.),
    ] {
        let value = feature(&y, "linear_trend", json!({"attr": attr}));
        assert_close(value, expected, attr);
    }
}

#[test]
fn grouping_three_observations_triples_the_slope() {
    let y = trend();

    for op in ["mean", "min", "max", "median", "25%", "75%"] {
        let params = json!({"attr": "slope", "chunk_len": 3, "f_agg": op});
        let slope = feature(&y, "agg_linear_trend", params);
        assert_close(slope, 6., op);
    }
}

#[test]
fn first_order_autoregression_finds_a_unit_root_on_a_line() {
    let lag = feature(&trend(), "ar_coefficient", json!({"k": 1, "coeff": 1}));

    assert_close(lag, 1., "lag coefficient");
}

#[test]
fn benford_correlation_is_bounded() {
    let correlation = feature(&trend(), "benford_correlation", json!({}));

    assert!((-1. ..=1.).contains(&correlation));
}

#[test]
fn autocorrelation_variance_agrees_with_standard_deviation() {
    let y = chirp();
    let summary = |op| feature(&y, "agg_autocorrelation", json!({"maxlag": 5, "f_agg": op}));

    assert_close(summary("std").powi(2), summary("var"), "variance");
}

#[test]
fn first_partial_autocorrelation_corrects_for_the_lost_pair() {
    let y = chirp();
    let expected = numerics::autocorrelation(&y, 1) * 60. / 59.;

    let partial = feature(&y, "partial_autocorrelation", json!({"lag": 1}));

    assert_close(partial, expected, "lag one");
}

#[test]
fn dickey_fuller_selects_a_lag_and_reports_significance() {
    let y = chirp();
    let adf = |attr, criterion| {
        let params = json!({"attr": attr, "autolag": criterion});
        feature(&y, "augmented_dickey_fuller", params)
    };

    assert!(adf("usedlag", "bic") >= 0.);
    assert!(adf("teststat", "aic").is_finite());
    assert!((0. ..=1.).contains(&adf("pvalue", "aic")));
}

#[test]
fn fitted_drift_has_a_finite_coefficient_and_fixed_point() {
    let y = chirp();

    for name in ["friedrich_coefficients", "max_langevin_fixed_point"] {
        let value = feature(&y, name, json!({"m": 2, "r": 8, "coeff": 1}));
        assert!(value.is_finite(), "{name} was {value}");
    }
}

#[test]
fn undefined_features_return_nan_on_short_or_empty_history() {
    for (name, params) in [
        ("fft_coefficient", json!({"attr": "real", "coeff": 11})),
        ("cwt_coefficients", json!({"coeff": 8})),
        ("augmented_dickey_fuller", json!({"attr": "teststat"})),
        ("permutation_entropy", json!({"dimension": 8, "tau": 1})),
        ("agg_linear_trend", json!({"chunk_len": 10})),
        ("partial_autocorrelation", json!({"lag": 0})),
        ("partial_autocorrelation", json!({"lag": 8})),
        ("query_similarity_count", json!({"query": []})),
        ("ar_coefficient", json!({"k": 12})),
        ("friedrich_coefficients", json!({"m": 2, "r": 3})),
    ] {
        for y in [&[1.; 6][..], &[]] {
            let value = feature(y, name, params.clone());
            assert!(value.is_nan(), "{name} {params} on {y:?} returned {value}");
        }
    }
}
