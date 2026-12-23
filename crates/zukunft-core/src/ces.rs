//! Complex exponential smoothing, using the three-pass backfit and parameter
//! bounds from StatsForecast 2.1.1 ces.cpp and ces.py (Apache-2.0).
use crate::intervals::{quantiles, Stream};
use crate::numerics::mean;
use crate::smoothing::{minimize, seasonal};
use crate::{Fit, Forecast, Result, Spec, State};

fn advance(level: &mut [f64], a: f64, b: f64, error: f64) {
    let (real, imag) = (level[0], level[1]);
    level[0] = (a - b).mul_add(error, (b - 1.).mul_add(imag, real));
    level[1] = (a + b).mul_add(error, (1. - a).mul_add(imag, real));
}

fn step(
    levels: &mut [f64],
    period: usize,
    t: usize,
    kind: &str,
    params: &[f64],
    obs: Option<f64>,
) -> (f64, f64) {
    let phase = 2 * (t % period);
    let primary = if kind == "S" { phase } else { 0 };
    let seasonal = if kind == "P" || kind == "F" {
        levels[phase + 2]
    } else {
        0.
    };
    let forecast = levels[primary] + seasonal;
    let e = obs.unwrap_or(forecast) - levels[primary] - seasonal;
    advance(&mut levels[primary..], params[0], params[1], e);
    match kind {
        "F" => advance(&mut levels[phase + 2..], params[2], params[3], e),
        "P" => levels[phase + 2] = params[2].mul_add(e, levels[phase + 2]),
        _ => (),
    }
    (forecast, seasonal)
}

fn initial(y: &[f64], p: usize, kind: &str) -> Vec<f64> {
    let baseline = mean(&y[..if kind == "N" { y.len().min(10) } else { p }]);
    let mut levels = vec![baseline, baseline / 1.1];
    if kind == "S" {
        levels.clear();
        for v in &y[..p] {
            levels.extend([*v, *v / 1.1]);
        }
    } else if kind == "P" || kind == "F" {
        for seasonal in seasonal(y, p, false) {
            levels.extend([seasonal, seasonal / 1.1]);
        }
    }
    levels
}

/// Only the last period of complex pairs is needed. The next pass begins at
/// the far end of a predicted cycle and consumes those pairs in reverse.
fn backcast(y: &[f64], p: usize, kind: &str, params: &[f64], start: &[f64]) -> Vec<f64> {
    let mut levels = start.to_vec();
    let mut reversed = levels.clone();
    for backward in [false, true] {
        let n = y.len();
        for t in 0..n {
            let obs = y[if backward { n - 1 - t } else { t }];
            step(&mut levels, p, t, kind, params, Some(obs));
        }
        let offset = if kind == "S" { 0 } else { 2 };
        for j in 0..p {
            step(&mut levels, p, n + j, kind, params, None);
            if j == 0 {
                reversed[..offset].copy_from_slice(&levels[..offset]);
            }
            if kind != "N" {
                let target = offset + 2 * (p - 1 - j);
                let from = offset + 2 * ((n + j) % p);
                reversed[target..target + 2].copy_from_slice(&levels[from..from + 2]);
            }
        }
        std::mem::swap(&mut levels, &mut reversed);
    }
    levels
}

pub(super) fn fit(spec: &Spec, y: &[f64], previous: Option<&State>) -> Result<Fit> {
    let automatic = spec.model.is_empty() || spec.model == "Z";
    if !automatic && spec.model != "N" && (spec.period() < 2 || spec.period() > y.len() / 2) {
        return Err("seasonal AutoCES requires two complete seasons".into());
    }
    let mut best = None;
    let mut score = f64::INFINITY;
    for kind in ["N", "S", "P", "F"] {
        let p = if kind == "N" { 1 } else { spec.period() };
        if (!automatic && spec.model != kind)
            || previous.is_some_and(|s| s.selected != kind)
            || (kind != "N" && (p < 2 || p > y.len() / 2))
        {
            continue;
        }
        let start = initial(y, p, kind);
        let init: &[f64] = match kind {
            "F" => &[1.3, 1., 1.3, 1.],
            "P" => &[1.3, 1., 0.1],
            _ => &[1.3, 1.],
        };
        let n = y.len() as f64;
        let evaluate = |x: &[f64], mut fitted: Option<&mut Vec<f64>>| {
            let mut levels = backcast(y, p, kind, x, &start);
            let mut sse = 0.;
            for (i, &obs) in y.iter().enumerate() {
                let (point, _) = step(&mut levels, p, i, kind, x, Some(obs));
                let e = point - obs;
                sse = e.mul_add(e, sse);
                if let Some(pred) = &mut fitted {
                    pred.push(point);
                }
            }
            (levels, sse)
        };
        let params = if let Some(old) = previous {
            old.params.clone()
        } else {
            minimize(
                init,
                &[(0.01, 1.8), (0.01, 1.9), (0.01, 1.5), (0.01, 1.5)],
                true,
                1e-4,
                1000,
                |x| {
                    let sse = evaluate(x, None).1;
                    if sse.is_finite() {
                        (n * sse.ln()).max(-1e10)
                    } else {
                        f64::INFINITY
                    }
                },
            )
            .0
        };
        let mut fitted = Vec::with_capacity(y.len());
        let (levels, sse) = evaluate(&params, Some(&mut fitted));
        let k = (params.len() + 1) as f64;
        let likelihood = (n * sse.ln()).max(-1e10);
        let aic = likelihood + 2. * k;
        let df = (n - k - 1.).max(1.);
        let criterion = aic + 2. * k * (k + 1.) / df;
        if sse.is_finite() && criterion < score {
            let state = State {
                selected: kind.into(),
                levels,
                params,
                ..Default::default()
            };
            let mut fit = Fit::new(y, state, fitted);
            fit.aic = Some(aic);
            fit.likelihood = Some(-0.5 * likelihood);
            fit.state.sigma = (sse / df).sqrt();
            best = Some(fit);
            score = criterion;
        }
    }
    best.ok_or_else(|| "no stable complex smoother found".into())
}

pub(super) fn predict(spec: &Spec, s: &State, h: usize) -> Forecast {
    let mut levels = s.levels.clone();
    let mut out = Forecast::new(vec![0.; h], s.sigma);
    let mut impulse = vec![0.; levels.len()];
    let mut variance = 1.;
    for i in 0..h {
        (out.point[i], out.seasonal[i]) = step(
            &mut levels,
            spec.period(),
            s.n + i,
            &s.selected,
            &s.params,
            None,
        );
        let impact = step(
            &mut impulse,
            spec.period(),
            s.n + i,
            &s.selected,
            &s.params,
            (i == 0).then_some(1.),
        )
        .0;
        variance += impact.powi(2);
        out.sd[i] *= variance.sqrt();
    }
    if !spec.quantiles.is_empty() && s.sigma > 0. {
        out.quantiles = vec![Vec::with_capacity(h); spec.quantiles.len()];
        let p = if s.selected == "N" { 1 } else { spec.period() };
        let components = s.params.len();
        let mut rng = Stream::ces();
        let mut draws = vec![vec![0.; 5000]; h];
        // The reference perturbs the full fitted state matrix. Retain only
        // the final cycle but consume the same random stream for every row.
        let mut levels = s.levels.clone();
        for path in 0..5000 {
            levels.copy_from_slice(&s.levels);
            for _ in 0..s.n * components {
                rng.gaussian();
            }
            for j in 0..p {
                let phase = 2 * ((s.n + j) % p);
                let mut noise = [0.; 4];
                for v in noise.iter_mut().take(components) {
                    *v = rng.gaussian() * s.sigma;
                }
                if s.selected == "S" {
                    levels[phase] += noise[0];
                    levels[phase + 1] += noise[1];
                } else {
                    if j + 1 == p {
                        levels[0] += noise[0];
                        levels[1] += noise[1];
                    }
                    if components > 2 {
                        levels[phase + 2] += noise[2];
                        levels[phase + 3] += noise[3];
                    }
                }
            }
            for _ in 0..p * components {
                rng.gaussian();
            }
            for (i, samples) in draws.iter_mut().enumerate() {
                samples[path] = step(&mut levels, p, s.n + i, &s.selected, &s.params, None).0;
            }
        }
        for (samples, &point) in draws.iter_mut().zip(&out.point) {
            quantiles(samples, &spec.quantiles, &mut out.quantiles, point);
        }
    }
    out
}

pub(super) fn propagate(spec: &Spec, s: &State, path: &mut [f64]) {
    let mut impulse = vec![0.; s.levels.len()];
    for (i, error) in path.iter_mut().enumerate() {
        let mut copy = impulse.clone();
        let predicted = step(
            &mut copy,
            spec.period(),
            s.n + i,
            &s.selected,
            &s.params,
            None,
        )
        .0;
        *error += predicted;
        step(
            &mut impulse,
            spec.period(),
            s.n + i,
            &s.selected,
            &s.params,
            Some(*error),
        );
    }
}
