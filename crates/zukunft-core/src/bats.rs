//! BATS innovations model of De Livera, Hyndman and Snyder (2011).
//! Circular phase buffers keep the cost per observation independent of cycle length.
use crate::numerics::{mean, normal_quantile};
use crate::tbats::{self, simplex, stationary, transform};
use crate::{Fit, Forecast, Result, Spec, State};
use serde::{Deserialize, Serialize};

// Keep points, intervals and simulations on the observation scale. The
// inverse approaches zero at a positive power's lower boundary, but has
// no finite continuation at a negative power's upper boundary.
fn inverse(x: f64, power: Option<f64>) -> Result<f64> {
    let value = match power {
        Some(1.) => x + 1.,
        Some(p) if p > 0. && p * x <= -1. => 0.,
        Some(p) if p < 0. && p * x <= -1. => {
            return Err("BATS prediction exceeds the negative Box-Cox power's domain".into());
        }
        _ => tbats::inverse(x, power),
    };
    if !value.is_finite() {
        return Err("BATS prediction is not finite on the original scale".into());
    }
    Ok(value)
}

#[derive(Clone, Serialize, Deserialize)]
struct Filter {
    level: f64,
    slope: f64,
    cycles: Vec<Vec<f64>>,
    disturbances: Vec<f64>,
    innovations: Vec<f64>,
    t: usize,
}

#[derive(Serialize, Deserialize)]
struct Parameters {
    power: Option<f64>,
    alpha: f64,
    beta: f64,
    phi: f64,
    gamma: Vec<f64>,
    ar: Vec<f64>,
    ma: Vec<f64>,
}

#[derive(Serialize, Deserialize)]
struct Memory {
    params: Parameters,
    seed: Filter,
    last: Filter,
    sigma: f64,
    trend: bool,
    damped: bool,
}

fn remember(history: &mut [f64], value: f64) {
    if !history.is_empty() {
        history.rotate_right(1);
        history[0] = value;
    }
}

impl Filter {
    fn zero(periods: &[usize], p: usize, q: usize) -> Self {
        Self {
            level: 0.,
            slope: 0.,
            cycles: periods.iter().map(|&m| vec![0.; m]).collect(),
            disturbances: vec![0.; p],
            innovations: vec![0.; q],
            t: 0,
        }
    }

    // Alternating least squares on the trend and phase indicators. Center
    // each cycle so shared offsets are assigned to the level just once.
    fn initialize(&mut self, values: &[f64], trend: bool) {
        let n = values.len();
        let mid = (n - 1) as f64 / 2.;
        let ss = n as f64 * ((n as f64).powi(2) - 1.) / 12.;
        let mut residual = values.to_vec();
        for _ in 0..20 {
            let center = mean(&residual);
            let slope = if trend && n > 1 {
                residual
                    .iter()
                    .enumerate()
                    .map(|(i, x)| (i as f64 - mid) * x)
                    .sum::<f64>()
                    / ss
            } else {
                0.
            };
            self.level += center - slope * (mid + 1.);
            self.slope += slope;
            for (i, x) in residual.iter_mut().enumerate() {
                *x -= center + slope * (i as f64 - mid);
            }
            let mut change = center.abs().max(slope.abs());
            for cycle in &mut self.cycles {
                let m = cycle.len();
                let mut offsets = vec![0.; m];
                for (i, x) in residual.iter().enumerate() {
                    offsets[i % m] += x;
                }
                for (j, value) in offsets.iter_mut().enumerate() {
                    *value /= (n / m + usize::from(j < n % m)) as f64;
                }
                let avg = mean(&offsets);
                self.level += avg;
                for (s, offset) in cycle.iter_mut().zip(&offsets) {
                    *s += offset - avg;
                    change = change.max(offset.abs());
                }
                for (i, x) in residual.iter_mut().enumerate() {
                    *x -= offsets[i % m];
                }
            }
            if self.cycles.is_empty() || change < 1e-10 {
                break;
            }
        }
    }

    fn seasonal(&self) -> f64 {
        self.cycles.iter().map(|s| s[self.t % s.len()]).sum()
    }

    // The predictable ARMA part enters the observation and every
    // smoothing update. Only the new innovation enters the MA history.
    fn step(&mut self, params: &Parameters, observed: Option<f64>, shock: f64) -> (f64, f64) {
        let correlated = params
            .ar
            .iter()
            .zip(&self.disturbances)
            .chain(params.ma.iter().zip(&self.innovations))
            .map(|(a, b)| a * b)
            .sum::<f64>();
        self.slope *= params.phi;
        self.level += self.slope;
        let prediction = self.level + self.seasonal() + correlated;
        let innovation = observed.map_or(shock, |x| x - prediction);
        let disturbance = correlated + innovation;
        self.level += params.alpha * disturbance;
        self.slope += params.beta * disturbance;
        for (cycle, gain) in self.cycles.iter_mut().zip(&params.gamma) {
            let phase = self.t % cycle.len();
            cycle[phase] += gain * disturbance;
        }
        remember(&mut self.disturbances, disturbance);
        remember(&mut self.innovations, innovation);
        self.t += 1;
        (prediction, innovation)
    }
}

struct Layout<'a> {
    periods: &'a [usize],
    bounds: Option<[f64; 2]>,
    trend: bool,
    damped: bool,
    p: usize,
    q: usize,
}

impl Layout<'_> {
    fn optimize(&self, y: &[f64], logs: f64) -> Memory {
        let mut start = vec![0.15];
        if self.trend {
            start.push(0.03);
        }
        if self.damped {
            start.push(0.95);
        }
        if let Some([lo, hi]) = self.bounds {
            if lo != hi {
                start.push((lo + hi) / 2.);
            }
        }
        start.extend(std::iter::repeat_n(0.05, self.periods.len()));
        start.extend(std::iter::repeat_n(0.1, self.p + self.q));
        let unpack = |x: &[f64]| {
            let mut iter = x.iter().copied();
            let alpha = iter.next().unwrap();
            let beta = if self.trend { iter.next().unwrap() } else { 0. };
            let phi = if self.damped {
                iter.next().unwrap()
            } else {
                1.
            };
            let power = self
                .bounds
                .map(|[lo, hi]| if lo == hi { lo } else { iter.next().unwrap() });
            let gamma = iter.by_ref().take(self.periods.len()).collect();
            let ar = iter.by_ref().take(self.p).collect();
            let ma = iter.collect();
            Parameters {
                power,
                alpha,
                beta,
                phi,
                gamma,
                ar,
                ma,
            }
        };
        let initialize = |power| {
            let values: Vec<_> = y.iter().map(|&v| transform(v, power)).collect();
            let mut seed = Filter::zero(self.periods, self.p, self.q);
            seed.initialize(&values, self.trend);
            (values, seed)
        };
        let fixed = self
            .bounds
            .is_none_or(|[lo, hi]| lo == hi)
            .then(|| initialize(self.bounds.map(|b| b[0])));
        let (_, solution) = simplex(start, |x| {
            let p = unpack(x);
            if !(0.0..=1.).contains(&p.alpha)
                || !(0.0..=p.alpha).contains(&p.beta)
                || !(0.8..=1.).contains(&p.phi)
                || p.gamma.iter().any(|g| !(0.0..=1. - p.alpha).contains(g))
                || self
                    .bounds
                    .is_some_and(|[lo, hi]| !(lo..=hi).contains(&p.power.unwrap()))
                || !stationary(&p.ar, 1.)
                || !stationary(&p.ma, -1.)
            {
                return f64::INFINITY;
            }
            let variable;
            let (values, seed) = match &fixed {
                Some(pair) => pair,
                None => {
                    variable = initialize(p.power);
                    &variable
                }
            };
            let mut filter = seed.clone();
            let ss: f64 = values
                .iter()
                .map(|&v| filter.step(&p, Some(v), 0.).1.powi(2))
                .sum();
            objective(ss, y.len(), p.power, logs)
        });
        let params = unpack(&solution);
        let (_, seed) = fixed.unwrap_or_else(|| initialize(params.power));
        Memory {
            params,
            last: seed.clone(),
            seed,
            sigma: 0.,
            trend: self.trend,
            damped: self.damped,
        }
    }
}

fn objective(ss: f64, n: usize, power: Option<f64>, logs: f64) -> f64 {
    if !ss.is_finite() {
        return f64::INFINITY;
    }
    n as f64 * (ss / n as f64).ln() - 2. * (power.unwrap_or(1.) - 1.) * logs
}

impl Memory {
    fn evaluate(mut self, y: &[f64], logs: f64) -> Result<(Fit, Vec<f64>)> {
        let p = &self.params;
        if p.power.is_some() && y.iter().any(|&v| v <= 0.) {
            return Err("BATS Box-Cox requires positive observations".into());
        }
        self.last = self.seed.clone();
        let mut errors = Vec::with_capacity(y.len());
        let mut fitted = Vec::with_capacity(y.len());
        for &v in y {
            let (point, e) = self.last.step(p, Some(transform(v, p.power)), 0.);
            errors.push(e);
            fitted.push(inverse(point, p.power)?);
        }
        let ss = errors.iter().map(|e| e * e).sum::<f64>();
        self.sigma = (ss / y.len() as f64).sqrt();
        let cost = objective(ss, y.len(), p.power, logs);
        let ar = p.ar.len();
        let ma = p.ma.len();
        let (power, trend, damped) = (p.power.is_some(), self.trend, self.damped);
        let size = 2
            + usize::from(power)
            + 2 * usize::from(trend)
            + usize::from(damped)
            + self.seed.cycles.iter().map(Vec::len).sum::<usize>()
            + ar
            + ma;
        let state = State {
            selected: format!(
                "BATS(boxcox={power},trend={trend},damped={damped},arma=({ar},{ma}))"
            ),
            levels: [power, trend, damped, ar + ma > 0]
                .map(|v| u8::from(v) as f64)
                .to_vec(),
            params: [p.alpha, p.beta, p.phi]
                .into_iter()
                .chain(p.power)
                .chain(p.gamma.iter().chain(&p.ar).chain(&p.ma).copied())
                .collect(),
            payload: bincode::serialize(&self).map_err(|e| e.to_string())?,
            ..Default::default()
        };
        let mut result = Fit::new(y, state, fitted);
        result.aic = Some(cost + 2. * size as f64);
        result.likelihood = Some(-cost / 2.);
        Ok((result, errors))
    }
}

fn load(state: &State) -> Result<Memory> {
    bincode::deserialize(&state.payload).map_err(|e| e.to_string())
}

pub(super) fn fit(spec: &Spec, y: &[f64], previous: Option<&State>) -> Result<Fit> {
    let positive = y.iter().all(|&x| x > 0.);
    let logs = if positive {
        y.iter().map(|x| x.ln()).sum()
    } else {
        0.
    };
    if let Some(state) = previous {
        return Ok(load(state)?.evaluate(y, logs)?.0);
    }
    if spec.use_box_cox == Some(true) && !positive {
        return Err("BATS Box-Cox requires positive observations".into());
    }
    let mut periods: Vec<_> = spec.periods.iter().copied().filter(|&m| m > 1).collect();
    periods.sort_unstable();
    if periods.last().is_some_and(|&m| m > y.len()) {
        return Err("BATS needs a complete cycle of each seasonal period".into());
    }
    let mut best: Option<Fit> = None;
    let mut failure = "no stable BATS specification".to_owned();
    for power in [false, true] {
        if spec.use_box_cox.is_some_and(|v| v != power) || (power && !positive) {
            continue;
        }
        for (trend, damped) in [(false, false), (true, false), (true, true)] {
            if spec.use_trend.is_some_and(|v| v != trend)
                || spec.use_damped_trend.is_some_and(|v| v != damped)
            {
                continue;
            }
            let mut layout = Layout {
                periods: &periods,
                bounds: power.then(|| spec.box_cox_bounds.unwrap_or([0., 1.])),
                trend,
                damped,
                p: 0,
                q: 0,
            };
            // A particular trend may push a negative power past its support.
            // Keep searching other specifications in that case.
            let (mut candidate, errors) = match layout.optimize(y, logs).evaluate(y, logs) {
                Ok(fit) => fit,
                Err(error) => {
                    failure = error;
                    continue;
                }
            };
            if spec.use_arma_errors && errors.len() > 3 && errors.iter().any(|e| e.abs() > 1e-10) {
                (layout.p, layout.q) = crate::sarima::stationary_order(&errors);
                if layout.p + layout.q > 0 {
                    if let Ok((alternative, _)) = layout.optimize(y, logs).evaluate(y, logs) {
                        if alternative.aic < candidate.aic {
                            candidate = alternative;
                        }
                    }
                }
            }
            if candidate.aic.is_some_and(|aic| aic < f64::INFINITY)
                && best.as_ref().is_none_or(|b| candidate.aic < b.aic)
            {
                best = Some(candidate);
            }
        }
    }
    best.ok_or(failure)
}

pub(super) fn predict(spec: &Spec, state: &State, h: usize) -> Result<Forecast> {
    let mut memory = load(state)?;
    let p = &memory.params;
    let mut forecast = Forecast::new(vec![0.; h], 0.);
    let z: Vec<_> = spec.quantiles.iter().map(|&q| normal_quantile(q)).collect();
    forecast.quantiles = vec![vec![0.; h]; z.len()];
    let periods: Vec<_> = memory.last.cycles.iter().map(Vec::len).collect();
    let mut impulse = Filter::zero(&periods, p.ar.len(), p.ma.len());
    impulse.step(p, None, 1.);
    let mut variance = 1f64;
    for i in 0..h {
        let seasonal = memory.last.seasonal();
        let point = memory.last.step(p, None, 0.).0;
        forecast.point[i] = inverse(point, p.power)?;
        forecast.seasonal[i] = forecast.point[i] - inverse(point - seasonal, p.power)?;
        forecast.sd[i] = memory.sigma * variance.sqrt();
        for (level, values) in z.iter().zip(&mut forecast.quantiles) {
            values[i] = inverse(point + level * forecast.sd[i], p.power)?;
        }
        variance += impulse.step(p, None, 0.).0.powi(2);
    }
    Ok(forecast)
}

pub(super) fn simulate(state: &State, errors: &mut [f64], h: usize) -> Result<()> {
    let memory = load(state)?;
    let p = &memory.params;
    let mut base = memory.last.clone();
    let points: Vec<_> = (0..h)
        .map(|_| inverse(base.step(p, None, 0.).0, p.power))
        .collect::<Result<_>>()?;
    for path in errors.chunks_mut(h) {
        let mut filter = memory.last.clone();
        for (error, point) in path.iter_mut().zip(&points) {
            let shock = *error * memory.sigma / state.sigma.max(f64::EPSILON);
            *error = inverse(filter.step(p, None, shock).0 + shock, p.power)? - point;
        }
    }
    Ok(())
}
