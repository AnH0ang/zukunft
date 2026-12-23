//! Innovations state space exponential smoothing. Equations, initial states
//! and search follow StatsForecast 2.1.1 ets.cpp and ets.py (Apache-2.0).
use crate::numerics::mean;
use crate::smoothing::{minimize, seasonal};
use crate::{Fit, Forecast, Result, Spec, State};

#[derive(Clone, Copy)]
struct Form {
    error: u8,
    trend: u8,
    season: u8,
    damped: bool,
    period: usize,
}

#[derive(Clone)]
struct Recursion {
    form: Form,
    alpha: f64,
    beta: f64,
    gamma: f64,
    phi: f64,
    level: f64,
    slope: f64,
    cycle: Vec<f64>,
}

fn ratio(x: f64, y: f64) -> f64 {
    if y.abs() < 1e-10 {
        1e10
    } else {
        x / y
    }
}

impl Recursion {
    fn forecast(&self, phase: usize, psi: f64) -> (f64, f64) {
        let level = match self.form.trend {
            b'A' => psi.mul_add(self.slope, self.level),
            b'M' => self.level * self.slope.powf(psi),
            _ => self.level,
        };
        let forecast = match self.form.season {
            b'A' => level + self.cycle[phase],
            b'M' => level * self.cycle[phase],
            _ => level,
        };
        (forecast, level)
    }

    fn observe(&mut self, phase: usize, y: f64) {
        let (b, q) = match self.form.trend {
            b'A' => (self.phi * self.slope, self.level + self.phi * self.slope),
            b'M' => {
                let b = self.slope.powf(self.phi);
                (b, self.level * b)
            }
            _ => (0., self.level),
        };
        let p = match self.form.season {
            b'A' => y - self.cycle[phase],
            b'M' => ratio(y, self.cycle[phase]),
            _ => y,
        };
        let l = self.alpha.mul_add(p - q, q);
        if self.form.trend != b'N' {
            let r = if self.form.trend == b'A' {
                l - self.level
            } else {
                ratio(l, self.level)
            };
            self.slope = if self.alpha == 0. {
                b
            } else {
                (self.beta / self.alpha).mul_add(r - b, b)
            };
        }
        self.level = l;
        if self.form.season != b'N' {
            let t = if self.form.season == b'A' {
                y - q
            } else {
                ratio(y, q)
            };
            let s = self.cycle[phase];
            self.cycle[phase] = self.gamma.mul_add(t - s, s);
        }
    }

    fn evaluate(&mut self, y: &[f64], mut fitted: Option<&mut Vec<f64>>) -> (f64, f64) {
        let (mut sse, mut scale) = (0., 0.);
        for (i, &obs) in y.iter().enumerate() {
            let j = i % self.form.period;
            let pred = self.forecast(j, self.phi).0;
            let mut err = obs - pred;
            if self.form.error == b'M' {
                err /= if pred.abs() < 1e-10 {
                    pred + 1e-10
                } else {
                    pred
                };
                scale += if pred == 0. { 1e-8 } else { pred.abs() }.ln();
            }
            sse = err.mul_add(err, sse);
            if let Some(v) = &mut fitted {
                v.push(pred);
            }
            self.observe(j, obs);
        }
        // For an exactly deterministic fit the normal likelihood tends to
        // infinity. Use the smallest normal variance to keep the IC finite.
        let sum = if sse == 0. { f64::MIN_POSITIVE } else { sse };
        let cost = y.len() as f64 * sum.ln() + 2. * scale;
        (cost, sse)
    }

    fn restore(s: &State) -> Self {
        let form = Form {
            error: s.payload[0],
            trend: s.payload[1],
            season: s.payload[2],
            damped: s.payload[3] != 0,
            period: (s.levels.len() - 2).max(1),
        };
        Self {
            form,
            alpha: s.params[0],
            beta: s.params[1],
            gamma: s.params[2],
            phi: s.params[3],
            level: s.levels[0],
            slope: s.levels[1],
            cycle: s.levels[2..].to_vec(),
        }
    }
}

fn line(y: &[f64]) -> (f64, f64) {
    let n = y.len() as f64;
    let a = mean(y);
    let center = (n + 1.) / 2.;
    let beta = if n > 1. {
        y.iter()
            .enumerate()
            .map(|(i, &v)| ((i + 1) as f64 - center) * (v - a))
            .sum::<f64>()
            * 12.
            / (n * (n * n - 1.))
    } else {
        0.
    };
    (a - beta * center, beta)
}

/// Regress on a straight line and a first harmonic where three complete
/// periods for a centered moving average are unavailable.
fn short_seasons(y: &[f64], p: usize, multiply: bool) -> Vec<f64> {
    let mut gram = [[0.; 5]; 4];
    for (i, &obs) in y.iter().enumerate() {
        let t = (i + 1) as f64;
        let (sin, cos) = (std::f64::consts::TAU * t / p as f64).sin_cos();
        let row = [1., t, sin, cos, obs];
        for (j, values) in gram.iter_mut().enumerate() {
            for (v, &x) in values.iter_mut().zip(&row) {
                *v += x * row[j];
            }
        }
    }
    for i in 0..4 {
        let div = gram[i][i];
        if div.abs() < 1e-12 {
            continue;
        }
        let pivot = gram[i].map(|v| v / div);
        for (j, r) in gram.iter_mut().enumerate() {
            if j == i {
                *r = pivot;
            } else {
                let w = r[i];
                for (value, b) in r.iter_mut().zip(pivot) {
                    *value -= b * w;
                }
            }
        }
    }
    y.iter()
        .enumerate()
        .map(|(i, &v)| {
            let l = gram[0][4] + gram[1][4] * (i + 1) as f64;
            if multiply {
                ratio(v, l)
            } else {
                v - l
            }
        })
        .collect()
}

impl Form {
    fn initial(&self, y: &[f64]) -> Vec<f64> {
        let p = self.period;
        let mut cycle = Vec::new();
        let m = self.season == b'M';
        let size = (2 * p).max(10).min(y.len());
        let mut adjusted = y[..size].to_vec();
        if self.season != b'N' {
            let season = if y.len() < 3 * p {
                short_seasons(y, p, m)
            } else {
                seasonal(y, p, m)
            };
            cycle.extend(season[1..p].iter().rev().copied());
            for (v, &s) in adjusted.iter_mut().zip(season.iter().cycle()) {
                *v = if m { *v / s.max(0.01) } else { *v - s };
            }
            if m {
                for x in &mut cycle {
                    *x = x.max(0.01);
                }
                let total = cycle.iter().sum::<f64>();
                if total > p as f64 {
                    let scale = total + 0.01 * cycle.len() as f64;
                    for x in &mut cycle {
                        *x /= scale;
                    }
                }
            }
        }
        let mut init = if self.trend == b'N' {
            vec![mean(&adjusted)]
        } else {
            let (mut level, mut b) = line(&adjusted);
            if self.trend == b'A' {
                if (level + b).abs() < 1e-8 {
                    level *= 1.001;
                    b *= 0.999;
                }
            } else {
                let base = level + b;
                b = ratio(level + 2. * b, base);
                level = ratio(base, b);
                if level < 1e-8 || b < 1e-8 {
                    level = adjusted[0].max(1e-3);
                    b = (adjusted[1] / level).max(1e-3);
                }
            }
            vec![level, b]
        };
        init.extend(cycle);
        init
    }

    fn build(&self, x: &[f64], fixed: &[Option<f64>; 4], initial: Option<(f64, f64)>) -> Recursion {
        let mut free = x.iter().copied();
        let [alpha, beta, gamma, phi] = fixed.map(|v| v.unwrap_or_else(|| free.next().unwrap()));
        let (level, slope) = initial.unwrap_or_else(|| {
            let level = free.next().unwrap();
            let slope = if self.trend == b'N' {
                0.
            } else {
                free.next().unwrap()
            };
            (level, slope)
        });
        let mut cycle = free.rev().collect::<Vec<_>>();
        if self.season != b'N' {
            let total = if self.season == b'M' {
                self.period as f64
            } else {
                0.
            };
            cycle.insert(0, total - cycle.iter().rev().sum::<f64>());
        }
        Recursion {
            form: *self,
            alpha,
            beta,
            gamma,
            phi,
            level,
            slope,
            cycle,
        }
    }

    fn estimate(
        &self,
        spec: &Spec,
        y: &[f64],
        old: Option<&State>,
        upper: &mut [f64; 4],
    ) -> Option<(Fit, f64)> {
        let [mut alpha, mut beta, mut gamma, mut phi] =
            [spec.alpha, spec.beta, spec.gamma, spec.phi];
        if let Some(s) = old {
            [alpha, beta, gamma, phi] = [
                Some(s.params[0]),
                Some(s.params[1]),
                Some(s.params[2]),
                Some(s.params[3]),
            ];
        }
        if self.trend == b'N' {
            beta = Some(0.);
        }
        if self.season == b'N' {
            gamma = Some(0.);
        }
        if !self.damped {
            phi = Some(1.);
        }
        let fixed = [alpha, beta, gamma, phi];
        let a = alpha.unwrap_or(0.0001 + 0.2 * (upper[0] - 0.0001) / self.period as f64);
        if beta.is_none() {
            upper[1] = upper[1].min(a);
        }
        if gamma.is_none() {
            upper[2] = upper[2].min(1. - a);
        }
        let initial = [
            a,
            0.0001 + 0.1 * (upper[1] - 0.0001),
            0.0001 + 0.05 * (upper[2] - 0.0001),
            0.8 + 0.99 * (upper[3] - 0.8),
        ];
        let mut x = Vec::new();
        let mut bounds = Vec::new();
        for j in 0..4 {
            if fixed[j].is_none() {
                x.push(initial[j]);
                bounds.push((if j == 3 { 0.8 } else { upper[j].min(0.0001) }, upper[j]));
            }
        }
        let start = x.len();
        let fixed_state = spec.initial_level.zip(spec.initial_trend);
        let skip = if fixed_state.is_some() { 2 } else { 0 };
        let build = |params: &[f64]| self.build(params, &fixed, fixed_state);
        if let Some(s) = old {
            x.extend_from_slice(&s.params[4 + skip..]);
        } else {
            x.extend(self.initial(y).into_iter().skip(skip));
            bounds.resize(x.len(), (f64::NEG_INFINITY, f64::INFINITY));
            if x.len() + 1 >= y.len() {
                return None;
            }
            // Preserve a deterministic initial fit. Search on a flat
            // likelihood plateau can turn exact zeros into subnormal noise.
            if !x.is_empty() && build(&x).evaluate(y, None).1 != 0. {
                x = minimize(&x, &bounds, true, 1e-4, 1000, |params| {
                    let mut m = build(params);
                    if self.season == b'M' && m.cycle.iter().any(|&v| v < 0.) {
                        return f64::INFINITY;
                    }
                    let cost = m.evaluate(y, None).0;
                    if cost.is_finite() {
                        cost
                    } else {
                        f64::INFINITY
                    }
                })
                .0;
            }
        }
        let mut model = build(&x);
        let mut fitted = Vec::with_capacity(y.len());
        let (cost, sse) = model.evaluate(y, Some(&mut fitted));
        let k = if old.is_some() {
            x.len()
                + 1
                + usize::from(spec.alpha.is_none())
                + usize::from(self.season != b'N' && spec.gamma.is_none())
                + usize::from(self.trend != b'N' && spec.beta.is_none())
                + usize::from(self.damped && spec.phi.is_none())
        } else {
            x.len() + 1
        } as f64;
        let df = y.len() as f64 - k - 1.;
        let aic = cost + 2. * k;
        let aicc = aic + 2. * k * (k + 1.) / df;
        let mut levels = vec![model.level, model.slope];
        model.cycle.rotate_left(y.len() % self.period);
        levels.extend(model.cycle);
        let mut params = vec![model.alpha, model.beta, model.gamma, model.phi];
        if let Some((level, slope)) = fixed_state {
            params.extend([level, slope]);
        }
        params.extend_from_slice(&x[start..]);
        let state = State {
            params,
            levels,
            selected: format!(
                "ETS({},{}{},{})",
                self.error as char,
                self.trend as char,
                if self.damped { "d" } else { "" },
                self.season as char
            ),
            payload: vec![self.error, self.trend, self.season, u8::from(self.damped)],
            ..Default::default()
        };
        let mut fit = Fit::new(y, state, fitted);
        fit.likelihood = Some(-0.5 * cost);
        fit.aic = Some(aic);
        fit.state.sigma = (sse / df.max(1.)).sqrt();
        Some((fit, aicc))
    }
}

pub fn fit(spec: &Spec, y: &[f64], old: Option<&State>) -> Result<Fit> {
    let mut upper = [0.9999, 0.9999, 0.9999, 0.98];
    if let Some(s) = old {
        return Recursion::restore(s)
            .form
            .estimate(spec, y, old, &mut upper)
            .map(|v| v.0)
            .ok_or("cannot update ETS".into());
    }
    if spec.error_type == "M" && y.iter().any(|&v| v <= 0.) {
        return Err("multiplicative errors require a strictly positive series".into());
    }
    let constant = spec.initial_level.is_none() && y.iter().all(|&v| v == y[0]);
    let template = if constant {
        b"ANN".as_slice()
    } else {
        match (spec.kind.as_str(), spec.error_type.as_str()) {
            ("HoltWinters", "M") if spec.period() > 1 => b"MAM",
            ("HoltWinters", _) if spec.period() > 1 => b"AAA",
            ("Holt" | "HoltWinters", "M") => b"MAN",
            ("Holt" | "HoltWinters", _) => b"AAN",
            _ => spec.model.as_bytes(),
        }
    };
    if template.len() != 3 {
        return Err("expected ETS error, trend and seasonal components".into());
    }
    let mut best = None;
    let mut value = f64::INFINITY;
    let positive = y.iter().all(|&v| v > 0.);
    for &error in b"AM" {
        if (template[0] != b'Z' && template[0] != error) || (error == b'M' && !positive) {
            continue;
        }
        for &trend in b"NAM" {
            if (template[1] == b'Z' && trend == b'M')
                || (template[1] != b'Z' && template[1] != trend)
                || (error == b'A' && trend == b'M')
            {
                continue;
            }
            for &season in b"NAM" {
                let period = if season == b'N' { 1 } else { spec.period() };
                if (template[2] != b'Z' && template[2] != season)
                    || (season != b'N' && (period <= 1 || period >= y.len()))
                    || (error == b'A' && season == b'M')
                    || (trend == b'M' && season == b'A')
                {
                    continue;
                }
                for damped in [true, false] {
                    if (damped && trend == b'N') || (!damped && spec.phi.is_some() && trend != b'N')
                    {
                        continue;
                    }
                    let form = Form {
                        error,
                        trend,
                        season,
                        damped,
                        period,
                    };
                    if let Some((candidate, score)) = form.estimate(spec, y, None, &mut upper) {
                        if score < value {
                            best = Some(candidate);
                            value = score;
                        }
                    }
                }
            }
        }
    }
    best.ok_or_else(|| "no stable ETS candidate with enough observations".into())
}

pub fn predict(spec: &Spec, s: &State, h: usize) -> Forecast {
    let model = Recursion::restore(s);
    let mut out = Forecast::new(vec![0.; h], s.sigma);
    let mut psi = model.phi;
    // Fixed damping uses the geometric trend sum phi + phi² + ... .
    // For estimated damping retain StatsForecast's repeated first power.
    let next_power = if spec.phi.is_some() { 2 } else { 1 };
    for i in 0..h {
        let (v, l) = model.forecast(i % model.form.period, psi);
        out.point[i] = v;
        out.seasonal[i] = v - l;
        psi += model.phi.powi((i + next_power) as i32);
    }
    uncertainty(&model, &mut out, s.sigma * s.sigma);
    out
}

pub fn propagate(spec: &Spec, s: &State, errors: &mut [f64], h: usize) {
    let model = Recursion::restore(s);
    let reference = predict(spec, s, h);
    for path in errors.chunks_mut(h) {
        let mut m = model.clone();
        for (i, v) in path.iter_mut().enumerate() {
            let j = i % m.form.period;
            let obs = m.forecast(j, m.phi).0 + *v;
            m.observe(j, obs);
            *v = obs - reference.point[i];
        }
    }
}

/// Prediction variances for the three common ETS classes. In the additive
/// error case the level and slope impulses accumulate independently of phase.
fn uncertainty(m: &Recursion, out: &mut Forecast, variance: f64) {
    let h = out.point.len();
    let p = m.form.period;
    let (a, b, g, phi) = (m.alpha, m.beta, m.gamma, m.phi);
    if m.form.error == b'A' {
        let mut extra = 0.;
        let mut growth = 0.;
        for _ in 0..h.saturating_sub(1) / p {
            growth = if phi == 1. {
                growth + p as f64
            } else {
                growth * phi.powi(p as i32) + phi * (1. - phi.powi(p as i32)) / (1. - phi)
            };
            extra += g * (2. * (a + b * growth) + g);
        }
        let mut level = 1. + extra;
        let mut growth = 0.;
        for sd in &mut out.sd {
            *sd = (variance * level).sqrt();
            growth = phi * (1. + growth);
            level += (a + b * growth).powi(2);
        }
    } else if m.form.season != b'M' {
        let mut response = Vec::with_capacity(h);
        let mut moments = Vec::with_capacity(h);
        let mut growth = 0.;
        for (i, &pred) in out.point.iter().enumerate() {
            let correction = response
                .iter()
                .zip(moments.iter().rev())
                .map(|(r, m)| r * m)
                .sum::<f64>();
            let second = pred * pred + variance * correction;
            moments.push(second);
            out.sd[i] = ((1. + variance) * second - pred * pred).max(0.).sqrt();
            growth = phi * (1. + growth);
            let seasonal = if (i + 1).is_multiple_of(p) { g } else { 0. };
            let signal = if m.form.season == b'A' && m.form.trend == b'A' && !m.form.damped {
                a * b * growth
            } else {
                a + b * growth
            };
            response.push((signal + seasonal).powi(2));
        }
    } else {
        product_variance(m, variance, &mut out.sd);
    }
}

/// For multiplicative seasonality the state contains all level-seasonal
/// products. Propagate its covariance using the sparse seasonal shift. Each
/// row has only one or two active columns regardless of the period.
fn product_variance(m: &Recursion, variance: f64, out: &mut [f64]) {
    let p = m.form.period;
    let d = if m.form.trend == b'N' { 1 } else { 2 };
    let size = p * d;
    let mu = (m.level + m.slope) * m.cycle[0];
    let mut products = Vec::with_capacity(size);
    for v in [m.level, m.slope].into_iter().take(d) {
        products.extend(m.cycle.iter().rev().map(|s| s * v));
    }
    let mut rows = Vec::with_capacity(size);
    for i in 0..p {
        for r in 0..d {
            let signal = if r == 0 { m.alpha } else { m.beta };
            let g = if i == 0 { m.gamma } else { 0. };
            let mut transforms = [[0.; 3]; 2];
            for (j, a) in transforms.iter_mut().enumerate().take(d) {
                let transition = if r == 0 {
                    1.
                } else if j == 1 {
                    m.phi
                } else {
                    0.
                };
                *a = [
                    transition + variance * g * signal,
                    g * transition + signal,
                    g * signal,
                ];
            }
            rows.push((((i + p - 1) % p) * d, transforms));
        }
    }
    let mut covariance = vec![0.; size * size];
    let mut next = covariance.clone();
    for sd in out {
        let mut uncertainty = 0.;
        for i in size - d..size {
            for j in size - d..size {
                uncertainty += covariance[i * size + j];
            }
        }
        *sd = ((1. + variance) * uncertainty + variance * mu * mu)
            .max(0.)
            .sqrt();
        for (i, (a, left)) in rows.iter().enumerate() {
            for (j, (b, right)) in rows.iter().take(i + 1).enumerate() {
                let mut value = 0.;
                for (u, l) in left.iter().take(d).enumerate() {
                    for (v, r) in right.iter().take(d).enumerate() {
                        let c = covariance[(a + u) * size + b + v];
                        let second = c + products[a + u] * products[b + v];
                        value += l[0] * r[0] * c
                            + variance * (l[1] * r[1] + 2. * variance * l[2] * r[2]) * second;
                    }
                }
                next[i * size + j] = value;
                next[j * size + i] = value;
            }
        }
        std::mem::swap(&mut covariance, &mut next);
    }
}
