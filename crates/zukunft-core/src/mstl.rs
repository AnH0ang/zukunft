//! Multiple seasonal-trend decomposition by LOESS. Smoothing and boundary
//! conventions follow statsmodels 0.15.0's STL (BSD-3-Clause). The repeated
//! backfitting and trend forecast follow StatsForecast 2.1.1 (Apache-2.0).
use crate::{ets, Fit, Forecast, Result, Spec, State};

// Full vector blocks round their products before summation. The scalar tail
// uses fused multiply-add. Fix this order so very small components of nearly
// constant series are stable across CPU instruction sets.
fn weighted_sum(weights: &[f64], block: usize, f: impl Fn(usize) -> f64) -> f64 {
    let bulk = weights.len() / block * block;
    let mut sum = 0.;
    for (i, &w) in weights.iter().enumerate() {
        sum = if i < bulk {
            sum + w * f(i)
        } else {
            w.mul_add(f(i), sum)
        };
    }
    sum
}

/// Local regression at a one-based location. Locations zero and n+1
/// extrapolate one additional cycle at each edge of a seasonal subseries.
fn smooth(
    y: &[f64],
    where_: usize,
    span: usize,
    linear: bool,
    scratch: &mut [f64],
    robust: &[f64],
) -> f64 {
    let n = y.len();
    let len = span.min(n);
    let start = where_.saturating_sub(1 + span / 2).min(n - len);
    let radius = (where_
        .saturating_sub(start + 1)
        .max((start + len).saturating_sub(where_))
        + span.saturating_sub(n) / 2) as f64;
    let weights = &mut scratch[..len];
    let mut total = 0.;
    for (i, w) in weights.iter_mut().enumerate() {
        let distance = (start + i + 1).abs_diff(where_) as f64;
        *w = if distance > 0.999 * radius {
            0.
        } else if distance <= 0.001 * radius {
            1.
        } else {
            (1. - (distance / radius).powf(3.)).powf(3.)
        };
        if !robust.is_empty() {
            *w *= robust[start + i];
        }
        total += *w;
    }
    if total == 0. {
        if where_ == 0 || where_ > n {
            return smooth(y, where_.clamp(1, n), span, linear, scratch, robust);
        }
        return y[where_.saturating_sub(1).min(n - 1)];
    }
    for w in weights.iter_mut() {
        *w /= total;
    }
    if linear && radius > 0. {
        let center = weighted_sum(weights, 4, |i| (start + i + 1) as f64);
        let variance = weighted_sum(weights, 8, |i| ((start + i + 1) as f64 - center).powi(2));
        if variance.sqrt() > 0.001 * (n - 1) as f64 {
            let slope = (where_ as f64 - center) / variance;
            for (i, w) in weights.iter_mut().enumerate() {
                *w *= slope.mul_add((start + i + 1) as f64 - center, 1.);
            }
        }
    }
    weighted_sum(weights, 8, |i| y[start + i])
}

fn average(values: &[f64], window: usize) -> Vec<f64> {
    let mut sum = values[..window].iter().sum::<f64>();
    let mut result = Vec::with_capacity(values.len() + 1 - window);
    result.push(sum / window as f64);
    for (enter, leave) in values[window..].iter().zip(values) {
        sum += enter - leave;
        result.push(sum / window as f64);
    }
    result
}

pub(super) fn estimate(y: &[f64], p: usize, window: usize, season: &mut [f64]) -> Vec<f64> {
    let mut trend = vec![0.; y.len()];
    backfit(y, p, season, &mut trend, Seasonal::Constant(window), 5);
    trend
}

pub(super) enum Seasonal<'a> {
    Constant(usize),
    Linear { span: usize, weights: &'a [f64] },
}

/// Update the seasonal and trend components in place. MSTL uses a
/// constant seasonal smoother, STLForecast uses a local linear one.
pub(super) fn backfit(
    y: &[f64],
    p: usize,
    season: &mut [f64],
    trend: &mut [f64],
    smoother: Seasonal,
    iterations: usize,
) {
    let (window, linear, robust) = match smoother {
        Seasonal::Constant(window) => (window, false, &[][..]),
        Seasonal::Linear { span, weights } => (span, true, weights),
    };
    let n = y.len();
    let trend_window = (1.5 * p as f64 / (1. - 1.5 / window as f64)).ceil() as usize | 1;
    let low_window = (p + 1) | 1;
    let mut scratch = vec![0.; n];
    let mut cycle = Vec::with_capacity(n.div_ceil(p));
    let mut weights = Vec::with_capacity(n.div_ceil(p));
    let mut extended = vec![0.; n + 2 * p];
    let mut adjusted = vec![0.; n];
    for _ in 0..iterations {
        for offset in 0..p {
            cycle.clear();
            cycle.extend((offset..n).step_by(p).map(|i| y[i] - trend[i]));
            weights.clear();
            weights.extend(robust.iter().skip(offset).step_by(p).copied());
            for j in 0..cycle.len() + 2 {
                extended[j * p + offset] =
                    smooth(&cycle, j, window, linear, &mut scratch, &weights);
            }
        }
        let low = average(&average(&average(&extended, p), p), 3);
        for i in 0..n {
            season[i] = extended[i + p] - smooth(&low, i + 1, low_window, true, &mut scratch, &[]);
            adjusted[i] = y[i] - season[i];
        }
        for (i, v) in trend.iter_mut().enumerate() {
            *v = smooth(&adjusted, i + 1, trend_window, true, &mut scratch, robust);
        }
    }
}

pub fn fit(spec: &Spec, y: &[f64], previous: Option<&State>) -> Result<Fit> {
    let mut periods: Vec<_> = spec.periods.iter().copied().filter(|&p| p > 1).collect();
    periods.sort_unstable();
    if periods.last().is_some_and(|&p| p > y.len()) {
        return Err("MSTL requires at least one full cycle of each period".into());
    }
    let mut components = vec![vec![0.; y.len()]; periods.len()];
    let mut adjusted = y.to_vec();
    let mut trend = vec![0.; y.len()];
    for _ in 0..if periods.len() > 1 { 2 } else { 1 } {
        for (i, (&p, season)) in periods.iter().zip(&mut components).enumerate() {
            for (v, s) in adjusted.iter_mut().zip(season.iter()) {
                *v += s;
            }
            trend = estimate(&adjusted, p, 11 + 4 * i, season);
            for (v, s) in adjusted.iter_mut().zip(season.iter()) {
                *v -= s;
            }
        }
    }
    for (v, t) in adjusted.iter_mut().zip(trend) {
        *v = t + (*v - t);
    }
    let spec = Spec {
        kind: "AutoETS".into(),
        model: "ZZN".into(),
        ..Default::default()
    };
    let mut fit = ets::fit(&spec, &adjusted, previous)?;
    for (p, values) in periods.iter().zip(components) {
        for (v, s) in fit.fitted.iter_mut().zip(&values) {
            *v += s;
        }
        fit.state.seasonals.push(values[y.len() - p..].to_vec());
    }
    Ok(fit)
}

pub(super) fn predict(spec: &Spec, state: &State, h: usize) -> Forecast {
    let mut forecast = ets::predict(spec, state, h);
    for season in &state.seasonals {
        for i in 0..h {
            forecast.point[i] += season[i % season.len()];
            forecast.seasonal[i] += season[i % season.len()];
        }
    }
    forecast
}
