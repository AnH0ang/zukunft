//! Hyndman–Khandakar search. Visit each neighbor once, restarting at the
//! first strict AICc improvement and respecting the configured fit budget.
use super::{regress, residuals, History, Order};
use crate::numerics::mean;
use crate::{Fit, Result, Spec};
use std::collections::HashSet;

fn constant(y: &[f64]) -> bool {
    y.windows(2).all(|pair| pair[0] == pair[1])
}

/// KPSS level stationarity test with the short bandwidth used by auto.arima.
fn nonstationary(y: &[f64]) -> bool {
    if y.len() < 3 || constant(y) {
        return false;
    }
    let n = y.len() as f64;
    let lags = (3. * n.sqrt() / 13.).floor() as usize;
    let m = mean(y);
    let mut partial = 0.;
    let mut integrated = 0.;
    let mut variance = 0.;
    for (i, &obs) in y.iter().enumerate() {
        let v = obs - m;
        partial += v;
        integrated += partial * partial;
        variance += v * v;
        for j in 1..=lags.min(i) {
            variance += 2. * v * (y[i - j] - m) * (1. - j as f64 / (lags + 1) as f64);
        }
    }
    integrated > 0.463 * n * variance
}

fn differences(y: &[f64], x: &[Vec<f64>], p: usize) -> (usize, usize) {
    let mut data = if x.is_empty() {
        y.to_vec()
    } else {
        let mut cols = vec![vec![1.; y.len()]];
        cols.extend_from_slice(x);
        residuals(y, &cols, &regress(y, &cols))
    };
    let mut sd = 0;
    if p > 1 && p < y.len().div_ceil(2) && !constant(&data) {
        let mut seasonal = vec![0.; y.len()];
        let trend = crate::mstl::estimate(&data, p, 11, &mut seasonal);
        let variance = |v: &[f64]| {
            let a = mean(v);
            v.iter().map(|x| (x - a).powi(2)).sum::<f64>()
        };
        let detrended = data
            .iter()
            .zip(trend)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        let remainder = detrended
            .iter()
            .zip(seasonal)
            .map(|(a, b)| a - b)
            .collect::<Vec<_>>();
        if variance(&remainder) < 0.36 * variance(&detrended) {
            sd = 1;
            data = data[p..].iter().zip(&data).map(|(a, b)| a - b).collect();
        }
    }
    let mut d = 0;
    while d < 2 && nonstationary(&data) {
        d += 1;
        data = data.windows(2).skip(1).map(|w| w[1] - w[0]).collect();
    }
    (d, sd)
}

const STEPS: [[isize; 2]; 8] = [
    [-1, 0],
    [0, -1],
    [1, 0],
    [0, 1],
    [-1, -1],
    [-1, 1],
    [1, -1],
    [1, 1],
];

pub(super) fn automatic(spec: &Spec, y: &[f64], x: &[Vec<f64>], stationary: bool) -> Result<Fit> {
    let period = spec.period();
    let (d, sd) = if stationary {
        (0, 0)
    } else {
        differences(y, x, period)
    };
    let base = Order {
        period,
        regular: [0, d, 0],
        seasonal: [0, sd, 0],
        constant: d + sd <= 1,
    };
    let data = History::new(y, x, base);
    let n = y.len();
    let maximum = (n / 3).min(5).min(if period == 1 { 5 } else { period - 1 });
    let max_seasonal = if period <= 1 {
        0
    } else {
        (n / 3 / period).min(2)
    };
    if constant(&data.y) {
        return data
            .estimate(base, None, true, false)
            .map(|v| v.0)
            .ok_or("not enough observations for differencing".into());
    }
    let p = maximum.min(if n < 10 { 1 } else { 2 });
    let sp = if n < 10 { 0 } else { max_seasonal.min(1) };
    let one = maximum.min(1);
    let seasonal = max_seasonal.min(1);
    let mut best = None;
    let mut best_score = f64::INFINITY;
    let mut seen = HashSet::new();
    let mut evaluate = |order: Order| {
        if seen.len() >= spec.max_models.max(1) || !seen.insert(order) {
            return false;
        }
        if let Some((fit, criterion)) = data.estimate(order, None, true, false) {
            if criterion < best_score {
                best = Some(fit);
                best_score = criterion;
                return true;
            }
        }
        false
    };
    let mut current = base;
    for (ar, ma, sar, sma) in [
        (p, p, sp, sp),
        (0, 0, 0, 0),
        (one, 0, seasonal, 0),
        (0, one, 0, seasonal),
    ] {
        let candidate = Order {
            regular: [ar, d, ma],
            seasonal: [sar, sd, sma],
            ..base
        };
        if evaluate(candidate) {
            current = candidate;
        }
    }
    if base.constant
        && evaluate(Order {
            constant: false,
            ..base
        })
    {
        current = base;
    }
    'search: loop {
        for seasonal in [true, false] {
            let limit = if seasonal { max_seasonal } else { maximum };
            for [change_ar, change_ma] in STEPS {
                let mut next = current;
                let active = if seasonal {
                    &mut next.seasonal
                } else {
                    &mut next.regular
                };
                let Some(ar) = active[0].checked_add_signed(change_ar) else {
                    continue;
                };
                let Some(ma) = active[2].checked_add_signed(change_ma) else {
                    continue;
                };
                if ar > limit || ma > limit {
                    continue;
                }
                active[0] = ar;
                active[2] = ma;
                if evaluate(next) {
                    current = next;
                    continue 'search;
                }
            }
        }
        let next = Order {
            constant: !current.constant,
            ..current
        };
        if base.constant && evaluate(next) {
            current = next;
            continue;
        }
        // A drift and a lag can explain the same low-frequency variation.
        // Test a joint backward step before accepting a drift model for
        // which neither coefficient can be removed on its own.
        if current.constant && current.integrated() == 1 {
            for term in [0, 2] {
                let mut reduced = next;
                if reduced.regular[term] > 0 {
                    reduced.regular[term] -= 1;
                    if evaluate(reduced) {
                        current = reduced;
                        continue 'search;
                    }
                }
            }
        }
        break;
    }
    best.or_else(|| data.estimate(base, None, false, false).map(|t| t.0))
        .ok_or_else(|| "AutoARIMA did not find a stationary model".into())
}
