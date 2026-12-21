//! Standard, optimized and dynamic Theta methods. Equations and search
//! conventions adapted from StatsForecast 2.1.1 theta.cpp (Apache-2.0).
use crate::intervals::{quantiles, Stream};
use crate::numerics::{autocorrelation, mean};
use crate::smoothing::{minimize, seasonal};
use crate::{Fit, Forecast, Result, Spec, State};

#[derive(Clone, Copy)]
struct Line {
    level: f64,
    average: f64,
    intercept: f64,
    slope: f64,
}

impl Line {
    fn new(y: &[f64], dynamic: bool) -> Self {
        if dynamic {
            return Self {
                level: 0.,
                average: y[0],
                intercept: y[0],
                slope: 0.,
            };
        }
        let n = y.len() as f64;
        let average = mean(y);
        let weighted = y
            .iter()
            .enumerate()
            .map(|(i, &v)| (i + 1) as f64 * v)
            .sum::<f64>()
            / n;
        let slope = 6. * (2. * weighted - (n + 1.) * average) / (n * n - 1.);
        Self {
            level: 0.,
            average: y[0],
            intercept: average - (n + 1.) * slope / 2.,
            slope,
        }
    }

    fn point(&self, n: f64, alpha: f64, theta: f64) -> f64 {
        self.level
            + (1. - 1. / theta)
                * (self.intercept * (1. - alpha).powf(n)
                    + self.slope * (1. - (1. - alpha).powf(n + 1.)) / alpha)
    }

    fn observe(&mut self, n: f64, v: f64, alpha: f64, dynamic: bool) {
        self.level = alpha.mul_add(v, (1. - alpha) * self.level);
        let avg = (n * self.average + v) / (n + 1.);
        if dynamic {
            self.slope = ((n - 1.) * self.slope + 6. * (v - self.average) / (n + 1.)) / (n + 2.);
            self.intercept = avg - self.slope * (n + 2.) / 2.;
        }
        self.average = avg;
    }

    fn calculate(
        mut self,
        data: &[f64],
        dynamic: bool,
        x: &[f64],
        mut fitted: Option<&mut [f64]>,
    ) -> (Self, f64) {
        let alpha = x[1];
        let theta = x.get(2).copied().unwrap_or(2.);
        self.level = alpha.mul_add(data[0], (1. - alpha) * x[0]);
        if let Some(pred) = &mut fitted {
            pred[0] = if dynamic {
                data[0]
            } else {
                x[0] + (1. - 1. / theta) * (self.intercept + self.slope)
            };
        }
        let mut sse = 0.;
        for (i, &v) in data.iter().enumerate().skip(1) {
            let prediction = self.point(i as f64, alpha, theta);
            if let Some(pred) = &mut fitted {
                pred[i] = prediction;
            }
            if i >= 3 {
                sse += (v - prediction).powi(2);
            }
            self.observe(i as f64, v, alpha, dynamic);
        }
        (self, sse)
    }
}

fn adjust(y: &[f64], p: usize) -> (Vec<f64>, Vec<f64>, bool) {
    if p >= 4 && y.len() / 2 >= p {
        let energy = (1..p).map(|i| autocorrelation(y, i).powi(2)).sum::<f64>();
        let se = ((1. + 2. * energy) / y.len() as f64).sqrt();
        if autocorrelation(y, p).abs() > 1.6448536269514722 * se {
            let mut multiply = y.iter().all(|&x| x > 0.);
            let mut cycle = seasonal(y, p, multiply);
            if multiply && cycle.iter().any(|&v| v < 0.01) {
                multiply = false;
                cycle = seasonal(y, p, false);
            }
            let adjusted = y
                .iter()
                .zip(cycle.iter().cycle())
                .map(|(&v, &s)| if multiply { v / s } else { v - s })
                .collect();
            return (adjusted, cycle, multiply);
        }
    }
    (y.to_vec(), vec![0.], false)
}

pub fn fit(spec: &Spec, y: &[f64], old: Option<&State>) -> Result<Fit> {
    if y.len() <= 3 {
        return Err("Theta needs at least four observations".into());
    }
    let (data, mut cycle, multiply) = adjust(y, spec.period());
    let scale = (data.iter().map(|v| v.abs()).sum::<f64>() / data.len() as f64).max(1e-10);
    let mut best = None;
    let mut score = f64::INFINITY;
    for (method, id) in [
        ("standard", "STM"),
        ("optimized", "OTM"),
        ("dynamic", "DSTM"),
        ("dynamic_optimized", "DOTM"),
    ] {
        if old.map_or(spec.kind == "Theta" && spec.method != method, |s| {
            s.selected != id
        }) {
            continue;
        }
        let dynamic = id.starts_with('D');
        let initial = Line::new(&data, dynamic);
        let count = if id.contains('O') { 3 } else { 2 };
        let (x, cost) = if let Some(s) = old {
            let x = vec![s.params[2], s.params[0], s.params[1]];
            let cost = initial.calculate(&data, dynamic, &x, None).1 / scale;
            (x, cost)
        } else {
            minimize(
                &[data[0] / 2., 0.5, 2.][..count],
                &[(-1e10, 1e10), (0.1, 0.99), (1., 1e10)],
                true,
                1e-4,
                1000,
                |x| initial.calculate(&data, dynamic, x, None).1 / scale,
            )
        };
        if cost < score {
            score = cost;
            best = Some((initial, id, x));
        }
    }
    let (initial, id, x) = best.ok_or("no stable Theta model found")?;
    let mut fitted = vec![0.; y.len()];
    let (line, _) = initial.calculate(&data, id.starts_with('D'), &x, Some(&mut fitted));
    for (v, s) in fitted.iter_mut().zip(cycle.iter().cycle()) {
        *v = if multiply { *v * s } else { *v + s };
    }
    // Estimate innovations after the three-observation initialization. For
    // short histories use every residual, with a sample variance correction.
    let errors = y
        .iter()
        .zip(&fitted)
        .zip(cycle.iter().cycle())
        .skip(if y.len() >= 5 { 3 } else { 0 })
        .map(|((&obs, &pred), &season)| {
            if multiply {
                obs - pred
            } else {
                obs - pred + season
            }
        })
        .collect::<Vec<_>>();
    let center = mean(&errors);
    let variance =
        errors.iter().map(|e| (e - center).powi(2)).sum::<f64>() / (errors.len() - 1) as f64;
    let period = cycle.len();
    cycle.rotate_left(y.len() % period);
    let state = State {
        selected: id.into(),
        params: vec![x[1], x.get(2).copied().unwrap_or(2.), x[0]],
        levels: vec![line.level, line.average, line.intercept, line.slope, score],
        seasonals: vec![cycle],
        payload: vec![u8::from(multiply)],
        ..Default::default()
    };
    let mut fit = Fit::new(y, state, fitted);
    fit.state.sigma = variance.sqrt();
    Ok(fit)
}

fn future_line(state: &State) -> Line {
    Line {
        level: state.levels[0],
        average: state.levels[1],
        intercept: state.levels[2],
        slope: state.levels[3],
    }
}

pub fn predict(s: &State, h: usize, levels: &[f64]) -> Forecast {
    let mut out = Forecast::new(vec![0.; h], s.sigma);
    let mut line = future_line(s);
    let dynamic = s.selected.starts_with('D');
    let alpha = s.params[0];
    let theta = s.params[1];
    let cycle = &s.seasonals[0];
    for i in 0..h {
        let n = (s.n + i) as f64;
        let level = line.point(n, alpha, theta);
        let seasonal = cycle[i % cycle.len()];
        out.seasonal[i] = if s.payload[0] > 0 {
            level * (seasonal - 1.)
        } else {
            seasonal
        };
        out.point[i] = level + out.seasonal[i];
        out.sd[i] *= (1. + i as f64 * alpha * alpha).sqrt();
        line.observe(n, level, alpha, dynamic);
    }
    if !levels.is_empty() {
        out.quantiles = vec![Vec::with_capacity(h); levels.len()];
        let mut rng = Stream::theta();
        let mut trajectories = [future_line(s); 200];
        let mut draws = [0.; 200];
        for i in 0..h {
            let n = (s.n + i) as f64;
            let seasonal = cycle[i % cycle.len()];
            for (sample, trajectory) in draws.iter_mut().zip(&mut trajectories) {
                // StatsForecast's Monte Carlo forecasts are rounded to single
                // precision before and after the innovations are added.
                let baseline = trajectory.point(n, alpha, theta) as f32;
                let v = ((baseline as f64 + rng.gaussian() * s.sigma) as f32) as f64;
                trajectory.level = alpha * v + (1. - alpha) * trajectory.level;
                trajectory.average = (n * trajectory.average + v) / (n + 1.);
                trajectory.slope = ((n - 1.) * trajectory.slope
                    + 6. * (v - trajectory.average) / (n + 1.))
                    / (n + 2.);
                trajectory.intercept = trajectory.average - trajectory.slope * (n + 2.) / 2.;
                *sample = if s.payload[0] > 0 {
                    v * seasonal
                } else {
                    v + seasonal
                };
            }
            quantiles(&mut draws, levels, &mut out.quantiles, out.point[i]);
        }
    }
    out
}

pub fn propagate(s: &State, path: &mut [f64]) {
    let dynamic = s.selected.starts_with('D');
    let mut line = Line {
        level: 0.,
        average: 0.,
        intercept: 0.,
        slope: 0.,
    };
    for (i, e) in path.iter_mut().enumerate() {
        let n = (s.n + i) as f64;
        let cycle = &s.seasonals[0];
        let scale = if s.payload[0] > 0 {
            cycle[i % cycle.len()]
        } else {
            1.
        };
        let delta = line.point(n, s.params[0], s.params[1]) + *e / scale;
        line.observe(n, delta, s.params[0], dynamic);
        *e = delta * scale;
    }
}
