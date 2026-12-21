//! Numerical identities for feature calculators and shared diagnostics.
use serde_json::{json, Value};
use zukunft_core::{calculators::Calculator, numerics};

fn calculate(kind: &str, params: Value, y: &[f64]) -> f64 {
    Calculator {
        kind: kind.into(),
        params: params.to_string(),
    }
    .value(y)
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-8, "got {a}, expected {b}");
}

#[test]
fn entropy_and_pattern_matching() {
    let v = [1., 2., 3., 1., 2., 3., 1., 2., 3.];
    close(
        calculate("binned_entropy", json!({"max_bins":3}), &v),
        3f64.ln(),
    );
    close(
        calculate(
            "query_similarity_count",
            json!({"query":[3,6,9],"threshold":1e-8}),
            &v,
        ),
        3.,
    );
    close(
        calculate("matrix_profile", json!({"m":3,"feature":"median"}), &v),
        0.,
    );
    let uniform = [1.; 12];
    close(
        calculate("approximate_entropy", json!({"m":2,"r":0.2}), &uniform),
        0.,
    );
    close(
        calculate(
            "permutation_entropy",
            json!({"dimension":3,"tau":2}),
            &uniform,
        ),
        0.,
    );
    close(
        calculate("lempel_ziv_complexity", json!({"bins":2}), &uniform),
        4. / 12.,
    );
    close(numerics::sample_entropy(&uniform), -(45f64 / 55.).ln());
    assert_eq!(numerics::period(&v.repeat(4)), 3);
    assert_eq!(numerics::period(&v[..4]), 1);
    assert_eq!(numerics::autocorrelation(&uniform, 1), 0.);
}

#[test]
fn frequency_and_wavelet_responses() {
    let y = [0., 1., 0., -1.].repeat(16);
    for (attr, value) in [("real", 0.), ("imag", -32.), ("angle", -90.), ("abs", 32.)] {
        close(
            calculate("fft_coefficient", json!({"attr":attr,"coeff":16}), &y),
            value,
        );
    }
    close(
        calculate("fft_aggregated", json!({"aggtype":"centroid"}), &y),
        16.,
    );
    let kurtosis = |x: &[f64]| calculate("fft_aggregated", json!({"aggtype":"kurtosis"}), x);
    assert!(kurtosis(&y).is_nan());
    // A unit impulse has equal magnitudes on bins 0..=4. Their variance
    // is 2 and their fourth central moment is 34/5.
    close(kurtosis(&[1., 0., 0., 0., 0., 0., 0., 0.]), 1.7);
    let at = |i| calculate("spkt_welch_density", json!({"coeff":i}), &y);
    assert!(at(16) > at(15) && at(16) > at(17));
    assert!(calculate("fourier_entropy", json!({"bins":5}), &y) > 0.);
    let mut impulse = [0.; 64];
    impulse[32] = 1.;
    impulse[33] = 0.4;
    let cwt = |i| calculate("cwt_coefficients", json!({"w":2,"coeff":i}), &impulse);
    assert!(cwt(32) > cwt(24));
    assert!(calculate("number_cwt_peaks", json!({"n":8}), &impulse) >= 1.);
    for statistic in ["variance", "skew", "kurtosis"] {
        assert!(calculate("fft_aggregated", json!({"aggtype":statistic}), &impulse).is_finite());
    }
}

#[test]
fn time_domain_and_lag_reductions() {
    let y: Vec<_> = (0..60).map(|t| 1. + 2. * t as f64).collect();
    for (attr, expected) in [
        ("slope", 2.),
        ("intercept", 1.),
        ("rvalue", 1.),
        ("stderr", 0.),
        ("pvalue", 0.),
    ] {
        close(
            calculate("linear_trend", json!({"attr":attr}), &y),
            expected,
        );
    }
    for op in ["mean", "min", "max", "median", "25%", "75%"] {
        close(
            calculate(
                "agg_linear_trend",
                json!({"attr":"slope","chunk_len":3,"f_agg":op}),
                &y,
            ),
            6.,
        );
    }
    let noise: Vec<_> = (0..60).map(|t| ((t * t + 7 * t) as f64).sin()).collect();
    let acf = |op| {
        calculate(
            "agg_autocorrelation",
            json!({"maxlag":5,"f_agg":op}),
            &noise,
        )
    };
    close(acf("std").powi(2), acf("var"));
    close(
        calculate("partial_autocorrelation", json!({"lag":1}), &noise),
        numerics::autocorrelation(&noise, 1) * 60. / 59.,
    );
    close(
        calculate("ar_coefficient", json!({"k":1,"coeff":1}), &y),
        1.,
    );
    let adf = |attr, criterion| {
        calculate(
            "augmented_dickey_fuller",
            json!({"attr":attr,"autolag":criterion}),
            &noise,
        )
    };
    assert!(adf("usedlag", "bic") >= 0.);
    assert!(adf("teststat", "aic").is_finite());
    assert!((0. ..=1.).contains(&adf("pvalue", "aic")));
    let params = json!({"m":2,"r":8,"coeff":1});
    assert!(calculate("friedrich_coefficients", params.clone(), &noise).is_finite());
    assert!(calculate("max_langevin_fixed_point", params, &noise).is_finite());
    assert!(calculate("benford_correlation", json!({}), &y).abs() <= 1.);
}

#[test]
fn undefined_features_stay_missing() {
    for (kind, args) in [
        ("fft_coefficient", json!({"attr":"real","coeff":11})),
        ("cwt_coefficients", json!({"coeff":8})),
        ("augmented_dickey_fuller", json!({"attr":"teststat"})),
        ("permutation_entropy", json!({"dimension":8,"tau":1})),
        ("agg_linear_trend", json!({"chunk_len":10})),
        ("partial_autocorrelation", json!({"lag":0})),
        ("partial_autocorrelation", json!({"lag":8})),
        ("query_similarity_count", json!({"query":[]})),
        ("ar_coefficient", json!({"k":12})),
        ("friedrich_coefficients", json!({"m":2,"r":3})),
    ] {
        assert!(calculate(kind, args.clone(), &[1.; 6]).is_nan());
        assert!(calculate(kind, args, &[]).is_nan());
    }
}
