//! Scalar search, distribution functions and diagnostics shared by kernels.
use statrs::function::erf::erfc_inv;

pub use anofox_forecast::models::arima::{difference, ndiffs_kpss, nsdiffs_seas};

pub fn normal_quantile(q: f64) -> f64 {
    -std::f64::consts::SQRT_2 * erfc_inv(2. * q)
}

pub fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

pub fn autocorrelation(y: &[f64], lag: usize) -> f64 {
    let m = mean(y);
    let var = y.iter().map(|v| (v - m).powi(2)).sum::<f64>();
    if var == 0. || lag >= y.len() {
        return 0.;
    }
    y.iter()
        .zip(&y[lag..])
        .map(|(a, b)| (a - m) * (b - m))
        .sum::<f64>()
        / var
}

pub fn golden(mut left: f64, mut right: f64, f: impl Fn(f64) -> f64) -> f64 {
    let r = (5f64.sqrt() + 1.) / 2.;
    let mut a = right - (right - left) / r;
    let mut b = left + (right - left) / r;
    let (mut fa, mut fb) = (f(a), f(b));
    while right - left > 1e-12 {
        if fa < fb {
            right = b;
            b = a;
            fb = fa;
            a = right - (right - left) / r;
            fa = f(a);
        } else if fb < fa {
            left = a;
            a = b;
            fa = fb;
            b = left + (right - left) / r;
            fb = f(b);
        } else {
            break;
        }
    }
    (right + left) * 0.5
}

pub use anofox_forecast::seasonality::STL;
pub use anofox_forecast::transform::boxcox_lambda;
pub use anofox_forecast::utils::optimization::{lbfgs_optimize, nelder_mead};

pub fn sample_entropy(y: &[f64]) -> f64 {
    let m = mean(y);
    let tolerance = 0.2 * (y.iter().map(|v| (v - m).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
    let (mut pairs, mut triples) = (0u64, 0u64);
    for (i, left) in y.windows(2).enumerate() {
        for j in i + 1..y.len() - 1 {
            if (left[0] - y[j]).abs() <= tolerance && (left[1] - y[j + 1]).abs() <= tolerance {
                pairs += 1;
                if j + 2 < y.len() && (y[i + 2] - y[j + 2]).abs() <= tolerance {
                    triples += 1;
                }
            }
        }
    }
    -(triples as f64 / pairs as f64).ln()
}

pub fn period(y: &[f64]) -> usize {
    if y.len() < 6 {
        return 1;
    }
    let centered = mean(y);
    let mid = (y.len() - 1) as f64 / 2.;
    let slope = y
        .iter()
        .enumerate()
        .map(|(i, v)| (i as f64 - mid) * (v - centered))
        .sum::<f64>()
        / (0..y.len()).map(|i| (i as f64 - mid).powi(2)).sum::<f64>();
    let z: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(i, v)| v - centered - slope * (i as f64 - mid))
        .collect();
    let mut best = (0.3, 1);
    let mut prior = autocorrelation(&z, 1);
    for lag in 2..=366.min(y.len() / 2) {
        let r = autocorrelation(&z, lag);
        if r > best.0 && r > prior && r >= autocorrelation(&z, lag + 1) {
            best = (r, lag);
        }
        prior = r;
    }
    best.1
}

/// Undo one difference at the given lag, in place.
pub(crate) fn integrate(path: &mut [f64], lag: usize) {
    for i in lag..path.len() {
        path[i] += path[i - lag];
    }
}

#[cfg(test)]
mod tests {
    use super::{autocorrelation, golden, normal_quantile};

    #[test]
    fn golden_search_recovers_the_vertex_of_a_quadratic() {
        let minimum = golden(-2., 4., |x| (x - 1.5).powi(2));
        assert!((minimum - 1.5).abs() < 1e-9);
    }

    #[test]
    fn normal_quantiles_bound_the_central_95_percent() {
        for (q, expected) in [(0.025, -1.959963985), (0.975, 1.959963985)] {
            let actual = normal_quantile(q);
            assert!((actual - expected).abs() < 1e-8, "q={q}: {actual}");
        }
    }

    #[test]
    fn a_series_is_perfectly_correlated_with_itself() {
        let correlation = autocorrelation(&[1., 2., 3.], 0);
        assert!((correlation - 1.).abs() < 1e-12);
    }
}
