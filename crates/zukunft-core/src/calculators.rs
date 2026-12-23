//! Scalar time-series reductions that require numerical kernels.
use crate::numerics::{autocorrelation, mean};
use nalgebra::{DMatrix, DVector};
use rustfft::{num_complex::Complex, FftPlanner};
use serde::Deserialize;
use serde_json::Value;
use statrs::distribution::{ChiSquared, ContinuousCDF, StudentsT};
use std::collections::{HashMap, HashSet};
use std::f64::consts::{PI, TAU};

#[derive(Deserialize)]
pub struct Calculator {
    pub kind: String,
    pub params: String,
}

fn variance(y: &[f64]) -> f64 {
    let m = mean(y);
    y.iter().map(|x| (x - m).powi(2)).sum::<f64>() / y.len() as f64
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() || !(0. ..=1.).contains(&q) {
        return f64::NAN;
    }
    let i = q * (sorted.len() - 1) as f64;
    let low = sorted[i.floor() as usize];
    low + i.fract() * (sorted[i.ceil() as usize] - low)
}

fn aggregate(y: &[f64], op: &str) -> f64 {
    if y.is_empty() {
        return f64::NAN;
    }
    match op {
        "mean" => mean(y),
        "var" | "variance" => variance(y),
        "std" => variance(y).sqrt(),
        "max" => y.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "min" => y.iter().copied().fold(f64::INFINITY, f64::min),
        "median" | "25%" | "75%" | "25" | "75" => {
            let mut z = y.to_vec();
            z.sort_unstable_by(f64::total_cmp);
            quantile(
                &z,
                match op {
                    "25%" | "25" => 0.25,
                    "75%" | "75" => 0.75,
                    _ => 0.5,
                },
            )
        }
        _ => f64::NAN,
    }
}

fn entropy(counts: impl Iterator<Item = usize>, total: usize) -> f64 {
    -counts
        .filter(|&c| c > 0)
        .map(|c| {
            let p = c as f64 / total as f64;
            p * p.ln()
        })
        .sum::<f64>()
}

fn symbols(y: &[f64], bins: usize) -> Vec<usize> {
    let low = aggregate(y, "min");
    let range = aggregate(y, "max") - low;
    y.iter()
        .map(|&x| (((x - low) / range * bins as f64) as usize).min(bins - 1))
        .collect()
}

fn binned(y: &[f64], bins: usize) -> f64 {
    let mut counts = vec![0; bins];
    for s in symbols(y, bins) {
        counts[s] += 1;
    }
    entropy(counts.into_iter(), y.len())
}

fn complexity(y: &[f64], bins: usize) -> f64 {
    let seq = symbols(y, bins);
    let mut phrases = HashSet::new();
    let mut start = 0;
    for end in 1..=seq.len() {
        if phrases.insert(&seq[start..end]) {
            start = end;
        }
    }
    phrases.len() as f64 / y.len() as f64
}

fn permutation(y: &[f64], d: usize, tau: usize) -> f64 {
    if d > y.len() || tau == 0 {
        return f64::NAN;
    }
    let mut counts = HashMap::new();
    for window in y.windows(d).step_by(tau) {
        let mut order: Vec<_> = (0..d).collect();
        order.sort_by(|&i, &j| window[i].total_cmp(&window[j]));
        *counts.entry(order).or_default() += 1;
    }
    let n = counts.values().sum();
    entropy(counts.into_values(), n)
}

fn approximate(y: &[f64], m: usize, r: f64) -> f64 {
    if y.len() <= m + 1 {
        return 0.;
    }
    let radius = r * variance(y).sqrt();
    let phi = |k: usize| {
        let n = (y.len() + 1 - k) as f64;
        y.windows(k)
            .map(|x| {
                let matches = y
                    .windows(k)
                    .filter(|z| x.iter().zip(z.iter()).all(|(a, b)| (a - b).abs() <= radius))
                    .count();
                (matches as f64 / n).ln()
            })
            .sum::<f64>()
            / n
    };
    (phi(m) - phi(m + 1)).abs()
}

fn coefficient(y: &[f64], k: usize) -> (f64, f64) {
    if k > y.len() / 2 {
        return (f64::NAN, f64::NAN);
    }
    let mult = -TAU * k as f64 / y.len() as f64;
    let (mut real, mut imag) = (0., 0.);
    for (i, x) in y.iter().enumerate() {
        let (s, c) = (i as f64 * mult).sin_cos();
        real += x * c;
        imag += x * s;
    }
    if k == 0 || k * 2 == y.len() {
        imag = 0.;
    }
    (real, imag)
}

fn spectral_moment(y: &[f64], kind: &str) -> f64 {
    let mut bins: Vec<_> = y.iter().map(|&v| Complex::new(v, 0.)).collect();
    FftPlanner::new()
        .plan_fft_forward(y.len())
        .process(&mut bins);
    let weights: Vec<_> = bins[..=y.len() / 2].iter().map(|bin| bin.norm()).collect();
    let sum = weights.iter().sum::<f64>();
    let moment = |power: i32, center: f64| {
        weights
            .iter()
            .enumerate()
            .map(|(i, f)| f * (i as f64 - center).powi(power))
            .sum::<f64>()
            / sum
    };
    let c = moment(1, 0.);
    let v = moment(2, c);
    match kind {
        "centroid" => c,
        "variance" => v,
        "skew" if v >= 0.5 => moment(3, c) / v.powf(1.5),
        "kurtosis" if v >= 0.5 => moment(4, c) / (v * v),
        _ => f64::NAN,
    }
}

fn welch(y: &[f64]) -> Vec<f64> {
    let n = y.len().min(256);
    if n == 1 {
        return vec![0.];
    }
    let hann: Vec<_> = (0..n)
        .map(|i| 0.5 * (1. - (TAU * i as f64 / n as f64).cos()))
        .collect();
    let denom = hann.iter().map(|w| w * w).sum::<f64>();
    let mut spectrum = vec![0.; n / 2 + 1];
    let fft = FftPlanner::new().plan_fft_forward(n);
    let mut scratch = vec![Complex::default(); fft.get_inplace_scratch_len()];
    let mut bins = vec![Complex::default(); n];
    let mut frames = 0;
    for segment in y.windows(n).step_by(n - n / 2) {
        let baseline = mean(segment);
        for ((bin, v), w) in bins.iter_mut().zip(segment).zip(&hann) {
            *bin = Complex::new((v - baseline) * w, 0.);
        }
        fft.process_with_scratch(&mut bins, &mut scratch);
        for (k, p) in spectrum.iter_mut().enumerate() {
            let scale = if k == 0 || k * 2 == n { 1. } else { 2. };
            *p += scale * bins[k].norm_sqr() / denom;
        }
        frames += 1;
    }
    spectrum.iter_mut().for_each(|p| *p /= frames as f64);
    spectrum
}

// Mexican-hat continuous transform, following the integrated wavelet convention.
// The finite-difference convolution uses the same precision as PyWavelets 1.10.
fn cwt(y: &[f64], width: usize, index: usize) -> f64 {
    if index >= y.len() || width > usize::MAX / 32 {
        return f64::NAN;
    }
    const N: usize = 4096;
    let dx = 16. / (N - 1) as f64;
    let step = (-8. + dx) + 8.;
    let amp = 2. / (3f64.sqrt() * PI.powf(0.25));
    let mut integral = [0.; N];
    let mut sum = 0.;
    for (i, v) in integral.iter_mut().enumerate() {
        let t = -8. + dx * i as f64;
        sum += amp * (1. - t * t) * (-t * t / 2.).exp();
        *v = sum * step;
    }
    let scale = width as f64;
    let conv = |at: usize| {
        (at.saturating_sub(16 * width)..=at.min(y.len() - 1))
            .map(|j| {
                let u = ((16 * width + j - at) as f64 / (scale * step)) as usize;
                y[j] * integral[u.min(N - 1)]
            })
            .sum::<f64>()
    };
    let mid = index + 8 * width;
    (conv(mid - 1) - conv(mid)) * scale.sqrt()
}

fn wavelet(y: &[f64], w: usize, i: usize) -> f64 {
    if i >= y.len() {
        return f64::NAN;
    }
    let n = y.len().min(w.saturating_mul(10));
    let scale = w as f64;
    let amp = 2. / ((3. * scale).sqrt() * PI.powf(0.25));
    let mut out = 0.;
    for k in 0..n {
        let j = i + k;
        if j >= n / 2 && j - n / 2 < y.len() {
            let t = ((k as f64 - (n - 1) as f64 * 0.5) / scale).powi(2);
            out += y[j - n / 2] * amp * (1. - t) * (-t / 2.).exp();
        }
    }
    out
}

fn wavelet_peaks(y: &[f64], n: usize) -> f64 {
    if y.len() < 3 {
        return 0.;
    }
    let mut tracks: Vec<(usize, usize, usize, usize)> = Vec::new();
    let base: Vec<_> = (0..y.len()).map(|i| wavelet(y, 1, i)).collect();
    for w in (1..=n).rev() {
        let x: Vec<_> = (0..y.len()).map(|i| wavelet(y, w, i)).collect();
        let old = tracks.clone();
        for i in 1..y.len() - 1 {
            if x[i] <= x[i - 1] || x[i] <= x[i + 1] {
                continue;
            }
            let best = old
                .iter()
                .enumerate()
                .filter(|(_, t)| t.1 - w <= 2 && t.0.abs_diff(i) <= w / 4)
                .min_by_key(|(_, t)| t.0.abs_diff(i));
            if let Some((j, (_, _, l, _))) = best {
                tracks[j] = (i, w, l + 1, i);
            } else {
                tracks.push((i, w, 1, i));
            }
        }
    }
    let width = y.len().div_ceil(20);
    tracks
        .into_iter()
        .filter(|&(i, w, l, _)| {
            let mut local =
                base[i.saturating_sub(width / 2)..(i + width.div_ceil(2)).min(y.len())].to_vec();
            local.sort_unstable_by(f64::total_cmp);
            l >= n.div_ceil(4) && (wavelet(y, w, i) / quantile(&local, 0.1)).abs() >= 1.
        })
        .count() as f64
}

fn trend(y: &[f64], attr: &str) -> f64 {
    let n = y.len() as f64;
    if n < 2. {
        return f64::NAN;
    }
    let mx = (n - 1.) / 2.;
    let my = mean(y);
    let xx = n * (n * n - 1.) / 12.;
    let yy = variance(y) * n;
    let xy = y
        .iter()
        .enumerate()
        .map(|(i, v)| (v - my) * (i as f64 - mx))
        .sum::<f64>();
    let slope = xy / xx;
    let r = (xy / (xx * yy).sqrt()).clamp(-1., 1.);
    match attr {
        "slope" => slope,
        "intercept" => my - slope * mx,
        "rvalue" => r,
        "stderr" if n == 2. => 0.,
        "stderr" => ((1. - r * r) * yy / xx / (n - 2.)).sqrt(),
        "pvalue" if n == 2. => {
            if yy == 0. {
                1.
            } else {
                0.
            }
        }
        "pvalue" => {
            let t = r.abs() * ((n - 2.) / (1. - r * r)).sqrt();
            StudentsT::new(0., 1., n - 2.).map_or(f64::NAN, |dist| 2. * dist.sf(t))
        }
        _ => f64::NAN,
    }
}

fn partial(y: &[f64], lag: usize) -> f64 {
    if lag == 0 {
        return f64::NAN;
    }
    if lag > y.len().saturating_div(2).saturating_sub(1) {
        return f64::NAN;
    }
    let acf = |k: usize| autocorrelation(y, k) * y.len() as f64 / (y.len() - k) as f64;
    let toeplitz = DMatrix::from_fn(lag, lag, |i, j| acf(i.abs_diff(j)));
    let rhs = DVector::from_fn(lag, |i, _| acf(i + 1));
    toeplitz.lu().solve(&rhs).map_or(f64::NAN, |v| v[lag - 1])
}

fn regression(
    y: &[f64],
    order: usize,
    start: usize,
    adf: bool,
) -> Option<(DVector<f64>, f64, f64)> {
    if y.len() <= start || start < order + usize::from(adf) {
        return None;
    }
    let p = 1 + order + usize::from(adf);
    let rows = y.len() - start;
    let x = DMatrix::from_fn(rows, p, |i, j| {
        let t = i + start;
        match j {
            0 => 1.,
            1 if adf => y[t - 1],
            _ if adf => y[t - j + 1] - y[t - j],
            _ => y[t - j],
        }
    });
    let b = DVector::from_fn(rows, |i, _| {
        if adf {
            y[start + i] - y[start + i - 1]
        } else {
            y[start + i]
        }
    });
    let inv = (x.transpose() * &x).try_inverse()?;
    let beta = &inv * x.transpose() * &b;
    let rss = (b - x * &beta).norm_squared();
    let stat = if adf && rows > p {
        beta[1] / (inv[(1, 1)] * rss / (rows - p) as f64).sqrt()
    } else {
        f64::NAN
    };
    Some((beta, rss, stat))
}

fn dickey_fuller(y: &[f64], attr: &str, criterion: &str) -> f64 {
    if y.len() < 4 || variance(y) == 0. {
        return f64::NAN;
    }
    let max_lag = ((12. * (y.len() as f64 / 100.).powf(0.25)).ceil() as usize).min(y.len() / 2 - 2);
    let n = (y.len() - max_lag - 1) as f64;
    let penalty = if criterion.eq_ignore_ascii_case("bic") {
        n.ln()
    } else {
        2.
    };
    let mut best = (f64::INFINITY, 0);
    for order in 0..=max_lag {
        if let Some((_, rss, _)) = regression(y, order, max_lag + 1, true) {
            let ic = n * (rss / n).ln() + penalty * order as f64;
            if ic < best.0 {
                best = (ic, order);
            }
        }
    }
    let k = best.1;
    let Some((_, _, stat)) = regression(y, k, k + 1, true) else {
        return f64::NAN;
    };
    match attr {
        "teststat" => stat,
        "usedlag" => k as f64,
        "pvalue" => {
            // MacKinnon response surface for a constant and one stochastic trend.
            let z = if stat < -1.61 {
                2.1659 + stat * (1.4412 + stat * 0.038269)
            } else {
                1.7339 + stat * (0.93202 + stat * (-0.12745 - stat * 0.010368))
            };
            if stat > 2.74 {
                1.
            } else if stat < -18.83 {
                0.
            } else {
                0.5 * statrs::function::erf::erfc(-z / 2f64.sqrt())
            }
        }
        _ => f64::NAN,
    }
}

fn kpss(y: &[f64], attr: &str, regression: &str, nlags: &Value) -> f64 {
    let n = y.len() as f64;
    if y.len() < 2 || y.iter().all(|v| *v == y[0]) {
        return f64::NAN;
    }
    // Critical values from Table 1 of Kwiatkowski et al. (1992).
    let (slope, critical) = match regression {
        "c" | "" => (0., [0.347, 0.463, 0.574, 0.739]),
        "ct" => (trend(y, "slope"), [0.119, 0.146, 0.176, 0.216]),
        _ => return f64::NAN,
    };
    let center = mean(y);
    let residuals: Vec<_> = y
        .iter()
        .enumerate()
        .map(|(i, v)| v - center - slope * (i as f64 - (n - 1.) / 2.))
        .collect();
    let covariance = |lag: usize| {
        residuals
            .iter()
            .zip(&residuals[lag..])
            .map(|(a, b)| a * b)
            .sum::<f64>()
            / n
    };
    let variance = covariance(0);
    if variance <= 0. || !variance.is_finite() {
        return f64::NAN;
    }
    let lags = match nlags {
        Value::Number(v) => match v.as_u64() {
            Some(k) if k < y.len() as u64 => k as usize,
            _ => return f64::NAN,
        },
        v if v == "legacy" => ((12. * (n / 100.).powf(0.25)).ceil() as usize).min(y.len() - 1),
        v if v.is_null() || v == "auto" => {
            // Data-dependent bandwidth of Hobijn, Franses and Ooms (2004).
            let (mut level, mut moment) = (variance, 0.);
            for k in 1..=n.powf(2. / 9.) as usize {
                let pair = 2. * covariance(k);
                level += pair;
                moment += k as f64 * pair;
            }
            ((1.1447 * (n * (moment / level).powi(2)).cbrt()) as usize).min(y.len() - 1)
        }
        _ => return f64::NAN,
    };
    if attr == "usedlag" {
        return lags as f64;
    }
    let mut long_run = variance;
    for k in 1..=lags {
        long_run += 2. * (1. - k as f64 / (lags + 1) as f64) * covariance(k);
    }
    let mut cumulative = 0.;
    let mut sum = 0.;
    for e in residuals {
        cumulative += e;
        sum += cumulative * cumulative;
    }
    let stat = sum / (n * n * long_run);
    if !stat.is_finite() || long_run <= 0. {
        return f64::NAN;
    }
    match attr {
        "" | "teststat" => stat,
        "pvalue" => {
            let probabilities = [0.1, 0.05, 0.025, 0.01];
            for i in 1..critical.len() {
                if stat <= critical[i] {
                    let weight = (stat - critical[i - 1]).max(0.) / (critical[i] - critical[i - 1]);
                    return probabilities[i - 1]
                        + weight * (probabilities[i] - probabilities[i - 1]);
                }
            }
            0.01
        }
        _ => f64::NAN,
    }
}

fn portmanteau(y: &[f64], attr: &str, lag: usize, model_df: usize, ljung: bool) -> f64 {
    if lag == 0 || lag >= y.len() || y.iter().all(|v| *v == y[0]) {
        return f64::NAN;
    }
    let n = y.len() as f64;
    let mut stat = 0.;
    for k in 1..=lag {
        let weight = if ljung { (n + 2.) / (n - k as f64) } else { 1. };
        stat += n * weight * autocorrelation(y, k).powi(2);
    }
    match attr {
        "" | "teststat" => stat,
        "pvalue" if lag > model_df => {
            ChiSquared::new((lag - model_df) as f64).map_or(f64::NAN, |dist| dist.sf(stat))
        }
        _ => f64::NAN,
    }
}

fn langevin(y: &[f64], degree: usize, bins: usize, coeff: Option<usize>) -> f64 {
    if degree >= y.len() || y.len() < 3 {
        return f64::NAN;
    }
    let mut sorted = y[..y.len() - 1].to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let mut means = Vec::new();
    for i in 0..bins {
        let lo = quantile(&sorted, i as f64 / bins as f64);
        let hi = quantile(&sorted, (i + 1) as f64 / bins as f64);
        if lo == hi {
            return f64::NAN;
        }
        let mut pair = (0., 0., 0.);
        for w in y.windows(2) {
            if (i == 0 || w[0] > lo) && w[0] <= hi {
                pair.0 += w[0];
                pair.1 += w[1] - w[0];
                pair.2 += 1.;
            }
        }
        if pair.2 > 0. {
            means.push((pair.0 / pair.2, pair.1 / pair.2));
        }
    }
    if means.len() <= degree {
        return f64::NAN;
    }
    let design = DMatrix::from_fn(means.len(), degree + 1, |i, j| means[i].0.powi(j as i32));
    let rhs = DVector::from_fn(means.len(), |i, _| means[i].1);
    let Ok(beta) = design.svd(true, true).solve(&rhs, 1e-12) else {
        return f64::NAN;
    };
    if let Some(k) = coeff {
        return degree
            .checked_sub(k)
            .map(|pos| beta[pos])
            .unwrap_or(f64::NAN);
    }
    if degree == 0 || beta[degree] == 0. {
        return f64::NAN;
    }
    let companion = DMatrix::from_fn(degree, degree, |i, j| {
        if j + 1 == degree {
            -beta[i] / beta[degree]
        } else if i == j + 1 {
            1.
        } else {
            0.
        }
    });
    companion
        .complex_eigenvalues()
        .iter()
        .map(|x| x.re)
        .fold(f64::NEG_INFINITY, f64::max)
}

fn normalise(x: &[f64]) -> Vec<f64> {
    let m = mean(x);
    let sd = variance(x).sqrt();
    x.iter()
        .map(|v| if sd == 0. { 0. } else { (v - m) / sd })
        .collect()
}

fn distance(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f64>()
        .sqrt()
}

impl Calculator {
    pub fn value(&self, y: &[f64]) -> f64 {
        if y.is_empty() {
            return f64::NAN;
        }
        let Ok(p) = serde_json::from_str::<Value>(&self.params) else {
            return f64::NAN;
        };
        let int = |key: &str| p[key].as_u64().unwrap_or(0) as usize;
        let number = |key: &str| p[key].as_f64().unwrap_or(0.);
        let s = |key: &str| p[key].as_str().unwrap_or("");
        let i = int("coeff");
        let bins = int("bins").max(1);
        let attr = s("attr");
        match self.kind.as_str() {
            "approximate_entropy" => approximate(y, int("m").max(1), number("r")),
            "permutation_entropy" => permutation(y, int("dimension").max(1), int("tau")),
            "lempel_ziv_complexity" => complexity(y, bins),
            "binned_entropy" => binned(y, int("max_bins").max(1)),
            "fourier_entropy" => binned(&welch(y), bins),
            "fft_coefficient" => {
                let (a, b) = coefficient(y, i);
                match attr {
                    "real" => a,
                    "imag" => b,
                    "angle" => b.atan2(a).to_degrees(),
                    "abs" => a.hypot(b),
                    _ => f64::NAN,
                }
            }
            "fft_aggregated" => spectral_moment(y, s("aggtype")),
            "spkt_welch_density" => welch(y).get(i).copied().unwrap_or(f64::NAN),
            "cwt_coefficients" => cwt(y, int("w").max(1), i),
            "number_cwt_peaks" => wavelet_peaks(y, int("n").min(y.len())),
            "linear_trend" | "linear_trend_timewise" => trend(y, attr),
            "agg_linear_trend" => {
                let width = int("chunk_len").max(1);
                if width >= y.len() {
                    return f64::NAN;
                }
                let z: Vec<_> = y.chunks(width).map(|v| aggregate(v, s("f_agg"))).collect();
                trend(&z, attr)
            }
            "agg_autocorrelation" => {
                let acf: Vec<_> = (1..=int("maxlag").min(y.len() - 1))
                    .map(|k| autocorrelation(y, k) * y.len() as f64 / (y.len() - k) as f64)
                    .collect();
                aggregate(&acf, s("f_agg"))
            }
            "partial_autocorrelation" => partial(y, int("lag")),
            "ar_coefficient" => regression(y, int("k"), int("k"), false)
                .and_then(|(v, _, _)| v.get(i).copied())
                .unwrap_or(f64::NAN),
            "augmented_dickey_fuller" => dickey_fuller(y, attr, s("autolag")),
            "kpss" => kpss(y, attr, s("regression"), &p["nlags"]),
            "ljung_box" | "box_pierce" => {
                let lag = if p["lag"].is_null() {
                    10.min(y.len() / 5)
                } else {
                    int("lag")
                };
                portmanteau(y, attr, lag, int("model_df"), self.kind == "ljung_box")
            }
            "friedrich_coefficients" => langevin(y, int("m"), int("r"), Some(i)),
            "max_langevin_fixed_point" => langevin(y, int("m"), int("r"), None),
            "query_similarity_count" => {
                let Some(query) = p["query"].as_array() else {
                    return f64::NAN;
                };
                let normalize = p["normalize"].as_bool().unwrap_or(true);
                let mut q = query.iter().filter_map(Value::as_f64).collect::<Vec<_>>();
                if q.len() < 3 {
                    return f64::NAN;
                }
                if normalize {
                    q = normalise(&q);
                }
                y.windows(q.len())
                    .filter(|w| {
                        let d = if normalize {
                            distance(&normalise(w), &q)
                        } else {
                            distance(w, &q)
                        };
                        d <= number("threshold")
                    })
                    .count() as f64
            }
            "matrix_profile" => {
                let width = int("windows").max(int("m")).max(3);
                let windows: Vec<_> = y.windows(width).map(normalise).collect();
                let mut profile = vec![f64::INFINITY; windows.len()];
                for (i, w) in windows.iter().enumerate() {
                    for j in i + width.div_ceil(4) + 1..windows.len() {
                        let d = distance(w, &windows[j]);
                        profile[i] = profile[i].min(d);
                        profile[j] = profile[j].min(d);
                    }
                }
                profile.retain(|d| d.is_finite());
                aggregate(&profile, s("feature"))
            }
            "benford_correlation" => {
                let mut counts = [0.; 9];
                let mut expected = [0.; 9];
                for v in y {
                    let leading = (v.abs() / 10f64.powf(v.abs().log10().floor())) as usize;
                    if (1..=9).contains(&leading) {
                        counts[leading - 1] += 1.;
                    }
                }
                for (i, v) in expected.iter_mut().enumerate() {
                    *v = (1. + 1. / (i + 1) as f64).log10();
                }
                let a = normalise(&counts);
                let b = normalise(&expected);
                a.iter().zip(&b).map(|(x, y)| x * y).sum::<f64>() / 9.
            }
            _ => f64::NAN,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{binned, coefficient, complexity, permutation, trend};

    const RAMP: [f64; 4] = [1., 2., 3., 4.];

    #[test]
    fn linear_trend_recovers_a_unit_slope() {
        let slope = trend(&RAMP, "slope");
        assert!((slope - 1.).abs() < 1e-12);
    }

    #[test]
    fn zero_frequency_coefficient_is_the_sum() {
        assert_eq!(coefficient(&RAMP, 0), (10., 0.));
    }

    #[test]
    fn two_equiprobable_bins_give_one_bit_of_entropy() {
        let entropy = binned(&RAMP, 2);
        assert!((entropy - std::f64::consts::LN_2).abs() < 1e-12);
    }

    #[test]
    fn increasing_windows_share_one_permutation() {
        assert_eq!(permutation(&RAMP, 3, 1), 0.);
    }

    #[test]
    fn three_identical_symbols_form_two_phrases() {
        assert_eq!(complexity(&[0.; 3], 2), 2. / 3.);
    }
}
