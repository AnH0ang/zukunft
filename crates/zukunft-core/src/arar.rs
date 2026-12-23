//! Memory shortening followed by a four-lag subset autoregression.
use crate::{numerics::mean, Result};
use nalgebra::{Matrix2, Matrix4, Vector2, Vector4};

/// Compose two lag polynomials in ascending powers of the backshift.
fn compose(left: &[f64], right: &[f64]) -> Vec<f64> {
    let mut result = vec![0.; left.len() + right.len() - 1];
    for (lag, &weight) in right.iter().enumerate().filter(|(_, w)| **w != 0.) {
        for (i, &v) in left.iter().enumerate() {
            result[i + lag] += weight * v;
        }
    }
    result
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn reduction(y: &[f64]) -> Option<Vec<f64>> {
    let n = y.len();
    let mut best = (f64::INFINITY, 0, 0.);
    for lag in 1..n.min(16) {
        let (x, target) = (&y[..n - lag], &y[lag..]);
        let slope = dot(x, target) / (dot(x, x) + f64::EPSILON);
        let sse: f64 = target
            .iter()
            .zip(x)
            .map(|(a, b)| (a - slope * b).powi(2))
            .sum();
        let ratio = sse / (dot(target, target) + f64::EPSILON);
        if ratio < best.0 {
            best = (ratio, lag, slope);
        }
    }
    let (ratio, delay, slope) = best;
    if ratio <= 8. / n as f64 || (slope >= 0.93 && delay > 2) {
        let mut filter = vec![0.; delay + 1];
        filter[0] = 1.;
        filter[delay] = -slope;
        return Some(filter);
    }
    if slope < 0.93 || n < 3 {
        return None;
    }
    let (x1, x2) = (&y[1..n - 1], &y[..n - 2]);
    let cross = dot(x1, x2);
    let gram = Matrix2::new(dot(x1, x1), cross, cross, dot(x2, x2));
    let target = Vector2::new(dot(x1, &y[2..]), dot(x2, &y[2..]));
    let svd = gram.svd(true, true);
    let beta = svd
        .solve(&target, 2. * f64::EPSILON * svd.singular_values.max())
        .ok()?;
    Some(vec![1., -beta[0], -beta[1]])
}

fn shorten(y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut series = y.to_vec();
    let mut filter = vec![1.];
    for _ in 0..3 {
        let Some(next) = reduction(&series) else {
            break;
        };
        series = series
            .windows(next.len())
            .map(|block| block.iter().rev().zip(&next).map(|(a, b)| a * b).sum())
            .collect();
        filter = compose(&filter, &next);
    }
    (series, filter)
}

/// Return the lag polynomial and innovation variance of the best Yule-Walker fit.
fn subset(centered: &[f64], depth: usize) -> Option<(Vec<f64>, f64)> {
    let n = centered.len();
    let cov: Vec<_> = (0..=depth)
        .map(|lag| dot(centered, &centered[lag.min(n)..]) / n as f64)
        .collect();
    if cov[0] == 0. {
        return Some((vec![1.], 0.));
    }
    let mut best = f64::INFINITY;
    let mut polynomial = vec![1.];
    for i in 2..depth - 1 {
        for j in i + 1..depth {
            for k in j + 1..=depth {
                let lags = [1, i, j, k];
                let gram = Matrix4::from_fn(|r, c| cov[lags[r].abs_diff(lags[c])]);
                let rhs = Vector4::from(lags.map(|lag| cov[lag]));
                // The biased autocovariance gives a positive definite system
                // for any nonzero series, even when some lags exceed its length.
                let Some(factor) = gram.cholesky() else {
                    continue;
                };
                let phi = factor.solve(&rhs);
                let variance = cov[0] - phi.dot(&rhs);
                if variance.is_finite() && variance < best {
                    best = variance;
                    polynomial = vec![0.; k + 1];
                    polynomial[0] = 1.;
                    for (lag, &b) in lags.iter().zip(&phi) {
                        polynomial[*lag] = -b;
                    }
                }
            }
        }
    }
    best.is_finite().then_some((polynomial, best))
}

fn autoregression(y: &[f64], depth: usize) -> Option<(Vec<f64>, f64, f64)> {
    let (mut series, memory) = shorten(y);
    let center = mean(&series);
    for v in &mut series {
        *v -= center;
    }
    let (poly, variance) = subset(&series, depth)?;
    let intercept = center * poly.iter().sum::<f64>();
    let mut coefficients = compose(&memory, &poly)[1..].to_vec();
    coefficients.iter_mut().for_each(|v| *v = -*v);
    while coefficients.last() == Some(&0.) {
        coefficients.pop();
    }
    Some((coefficients, intercept, variance))
}

fn contribution(coefficients: &[f64], history: &[f64]) -> f64 {
    coefficients
        .iter()
        .zip(history.iter().rev())
        .map(|(a, b)| a * b)
        .sum()
}

/// Fitted AR coefficients, level, innovation scale and historical predictions.
pub type Fit = (Vec<f64>, f64, f64, Vec<f64>);

pub fn fit(
    y: &[f64],
    max_ar_depth: Option<usize>,
    max_lag: Option<usize>,
    safe: bool,
) -> Result<Fit> {
    let n = y.len();
    if n == 0 || !y.iter().all(|v| v.is_finite()) {
        return Err("ARAR requires nonempty finite observations".into());
    }
    let (default_depth, default_lag) = match n {
        0..=12 => (n.div_ceil(3).max(4), n.div_ceil(2).max(4)),
        13..=40 => (13, 13),
        _ => (26, 40),
    };
    let depth = max_ar_depth.unwrap_or(default_depth);
    let lag = max_lag.unwrap_or(default_lag);
    let model = if n >= 5 && depth >= 4 && lag >= depth {
        autoregression(y, depth.min(n))
    } else {
        None
    };
    let (coefficients, intercept, variance) = match model {
        Some(fit) => fit,
        None if safe => {
            let level = mean(y);
            let variance =
                y.iter().map(|v| (v - level).powi(2)).sum::<f64>() / (n - 1).max(1) as f64;
            (Vec::new(), level, variance)
        }
        None => {
            return Err(
                "ARAR needs at least five observations and 4 <= max_ar_depth <= max_lag".into(),
            )
        }
    };
    let mut fitted = vec![f64::NAN; n];
    for (t, value) in fitted.iter_mut().enumerate().skip(coefficients.len()) {
        *value = intercept + contribution(&coefficients, &y[..t]);
    }
    Ok((coefficients, intercept, variance.max(1e-12).sqrt(), fitted))
}

pub fn predict(
    y: &[f64],
    coefficients: &[f64],
    intercept: f64,
    sigma: f64,
    h: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut path = y.to_vec();
    let mut impulses = Vec::with_capacity(h);
    let mut scale = Vec::with_capacity(h);
    let mut variance = 0.;
    for step in 0..h {
        path.push(intercept + contribution(coefficients, &path));
        let response = if step == 0 {
            1.
        } else {
            contribution(coefficients, &impulses)
        };
        impulses.push(response);
        variance += response * response;
        scale.push(sigma * variance.sqrt());
    }
    (path.split_off(y.len()), scale)
}
