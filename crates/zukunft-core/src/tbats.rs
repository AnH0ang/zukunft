//! Trigonometric exponential smoothing with Box-Cox, ARMA errors, trend and seasonal components.
//! Equations and search policy follow StatsForecast 2.1.1, tbats.py and src/tbats.cpp.
mod search;
use crate::{Fit, Forecast, Result, Spec, State};
use nalgebra::{linalg::Schur, DMatrix as Matrix, DVector as Vector};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

// Pairwise reduction keeps the simplex ordering stable when log likelihoods
// agree to the last few bits. NumPy uses blocks of 128 and eight accumulators.
fn pairwise(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 8 {
        return values.iter().sum();
    }
    if n > 128 {
        let half = (n / 2) & !7;
        return pairwise(&values[..half]) + pairwise(&values[half..]);
    }
    let (chunks, tail) = values.as_chunks::<8>();
    let mut lanes = chunks[0];
    for chunk in &chunks[1..] {
        for (sum, value) in lanes.iter_mut().zip(chunk) {
            *sum += value;
        }
    }
    let [a, b, c, d, e, f, g, h] = lanes;
    let combined = ((a + b) + (c + d)) + ((e + f) + (g + h));
    tail.iter().fold(combined, |sum, x| sum + x)
}

// Use the same elementary functions for the transform, Guerrero search and
// score on every target. System libm differences can reorder near-tied
// simplex vertices and lead to materially different forecast intervals.
pub(super) fn transform(x: f64, power: Option<f64>) -> f64 {
    match power {
        None => x,
        Some(p) if p.abs() < 1e-19 => pxfm::f_log(x),
        Some(p) if x > 0. => pxfm::f_expm1(p * pxfm::f_log(x)) / p,
        Some(p) => (-pxfm::f_exp(p * pxfm::f_log(-x)) - 1.) / p,
    }
}
fn inverse_state(x: f64, power: Option<f64>) -> f64 {
    match power {
        None => x,
        Some(0.) => pxfm::f_exp(x),
        Some(p) if 1. + p * x > 0. => pxfm::f_exp(pxfm::f_log1p(p * x) / p),
        Some(p) => -pxfm::f_exp(pxfm::f_log(-p * x - 1.) / p),
    }
}

// During estimation latent states may be negative. Forecasts instead use the
// ordinary inverse Box-Cox and retain the transformed value outside its support.
pub(super) fn inverse(x: f64, power: Option<f64>) -> f64 {
    if power.is_some_and(|p| p * x < -1.) {
        return x;
    }
    inverse_state(x, power)
}

fn least_squares(matrix: Matrix<f64>, target: &Vector<f64>) -> (Vector<f64>, bool) {
    let dimension = matrix.nrows().max(matrix.ncols());
    let svd = matrix.svd(true, true);
    let cutoff = svd.singular_values[0] * dimension as f64 * f64::EPSILON;
    let full_rank = svd.singular_values.iter().all(|&x| x > cutoff);
    (
        svd.solve(target, cutoff)
            .expect("SVD includes both factors"),
        full_rank,
    )
}

/// Sequential Fourier regression on deviations from a trailing two-period average.
fn harmonics(y: &mut [f64], period: usize) -> usize {
    let n = y.len();
    let mut sum = 0.;
    let z = Vector::from_iterator(
        n,
        y.iter().enumerate().map(|(i, x)| {
            sum += x;
            if i >= 2 * period {
                sum -= y[i - 2 * period];
            }
            x - sum / (i + 1).min(2 * period) as f64
        }),
    );
    let mut best = 1;
    let mut best_score = f64::INFINITY;
    let mut seasonal = Vector::zeros(n);
    for k in 1..=(period / 2).min((n - 1) / 2) {
        let terms = Matrix::from_fn(n, 2 * k, |i, j| {
            let angle = TAU * (j / 2 + 1) as f64 * i as f64 / period as f64;
            if j % 2 == 0 {
                pxfm::f_cos(angle)
            } else {
                pxfm::f_sin(angle)
            }
        });
        let (solution, full) = least_squares(terms.clone(), &z);
        if !full {
            break;
        }
        let fitted = terms * solution;
        let score =
            n as f64 * pxfm::f_log((&z - &fitted).norm_squared() / n as f64) + 4. * k as f64;
        if score < best_score {
            best = k;
            best_score = score;
            seasonal = fitted;
        } else if k >= best + 2 {
            break;
        }
    }
    for (x, s) in y.iter_mut().zip(seasonal.iter()) {
        *x -= s;
    }
    best
}

#[derive(Clone, Serialize, Deserialize)]
struct Structure {
    periods: Vec<(usize, usize)>,
    power: bool,
    trend: bool,
    damped: bool,
    ar: usize,
    ma: usize,
}

struct System {
    power: Option<f64>,
    obs: Vector<f64>,
    gain: Vector<f64>,
    transition: Matrix<f64>,
}

fn stable(matrix: Matrix<f64>, limit: f64) -> bool {
    // Platform hypot implementations can round a root just inside the
    // stability boundary up to the limit and change the simplex search.
    let limit_squared = limit * limit;
    Schur::try_new(matrix, f64::EPSILON, 500).is_some_and(|s| {
        s.complex_eigenvalues()
            .iter()
            .all(|v| v.norm_sqr() < limit_squared)
    })
}

pub(super) fn stationary(coefs: &[f64], sign: f64) -> bool {
    let Some(order) = coefs.iter().rposition(|c| c.abs() > 1e-8).map(|i| i + 1) else {
        return true;
    };
    let companion = Matrix::from_fn(order, order, |i, j| {
        if i == 0 {
            sign * coefs[j]
        } else if i == j + 1 {
            1.
        } else {
            0.
        }
    });
    stable(companion, 1. / 1.01)
}

pub(super) fn simplex(initial: Vec<f64>, cost: impl Fn(&[f64]) -> f64) -> (f64, Vec<f64>) {
    search::simplex(initial, cost)
}

impl Structure {
    fn initialization(&self, y: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let mut start = Vec::new();
        let mut scales = Vec::new();
        if self.power {
            start.push(search::guerrero(y, self.periods.last().unwrap().0));
            scales.push(0.001);
        }
        start.push(0.09);
        scales.push(0.01);
        if self.trend {
            start.push(0.05);
            scales.push(0.01);
        }
        if self.damped {
            start.push(0.999);
            scales.push(0.01);
        }
        scales.extend(std::iter::repeat_n(1e-5, 2 * self.periods.len()));
        scales.extend(std::iter::repeat_n(0.1, self.ar + self.ma));
        start.resize(scales.len(), 0.);
        (start, scales)
    }

    fn system(&self, params: &[f64]) -> System {
        let power = self.power.then(|| params[0]);
        let base = usize::from(self.power);
        let trend = usize::from(self.trend);
        let tau = 2 * self.periods.iter().map(|p| p.1).sum::<usize>();
        let m = 1 + trend + tau;
        let dim = m + self.ar + self.ma;
        let mut obs = Vector::zeros(dim);
        let mut gain = Vector::zeros(dim);
        let mut transition = Matrix::zeros(dim, dim);
        obs[0] = 1.;
        gain[0] = params[base];
        transition[(0, 0)] = 1.;
        if self.trend {
            let phi = if self.damped { params[base + 2] } else { 1. };
            gain[1] = params[base + 1];
            obs[1] = phi;
            transition[(0, 1)] = phi;
            transition[(1, 1)] = phi;
        }
        let offset = base + 1 + trend + usize::from(self.damped);
        let mut row = 1 + trend;
        for (i, &(period, k)) in self.periods.iter().enumerate() {
            for j in 0..k {
                let (s, c) = pxfm::f_sincos(TAU * (j + 1) as f64 / period as f64);
                let a = row + j;
                let b = a + k;
                transition[(a, a)] = c;
                transition[(a, b)] = s;
                transition[(b, a)] = -s;
                transition[(b, b)] = c;
                obs[a] = 1.;
                gain[a] = params[offset + i];
                gain[b] = params[offset + i + self.periods.len()];
            }
            row += 2 * k;
        }
        for (start, n) in [(m, self.ar), (m + self.ar, self.ma)] {
            if n > 0 {
                gain[start] = 1.;
                for i in 1..n {
                    transition[(start + i, start + i - 1)] = 1.;
                }
            }
        }
        for (j, &coef) in params[offset + 2 * self.periods.len()..].iter().enumerate() {
            obs[m + j] = coef;
            for i in 0..m {
                transition[(i, m + j)] = gain[i] * coef;
            }
            if self.ar > 0 {
                transition[(m, m + j)] = coef;
            }
        }
        System {
            power,
            obs,
            gain,
            transition,
        }
    }
    fn admissible(&self, model: &System) -> bool {
        if model.power.is_some_and(|p| !(0.0..=1.0).contains(&p))
            || (self.damped && !(0.8..=1.0).contains(&model.obs[1]))
        {
            return false;
        }
        let start = model.obs.len() - self.ar - self.ma;
        let (ar, ma) = model.obs.as_slice()[start..].split_at(self.ar);
        stationary(ar, 1.) && stationary(ma, -1.) && stable(model.closed_loop(), 1.01)
    }
}

struct Filter {
    state: Vector<f64>,
    fitted: Vec<f64>,
    errors: Vec<f64>,
    ss: f64,
}

impl System {
    fn closed_loop(&self) -> Matrix<f64> {
        &self.transition - &self.gain * self.obs.transpose()
    }

    // Pairwise dot product for damped trends and ARMA terms.
    fn projection(&self, state: &Vector<f64>) -> f64 {
        let (pairs, rest) = self.obs.as_slice().as_chunks::<2>();
        let mut lanes = [0.; 2];
        for (p, x) in pairs.iter().zip(state.as_slice().as_chunks::<2>().0) {
            lanes[0] += p[0] * x[0];
            lanes[1] += p[1] * x[1];
        }
        lanes[0] + lanes[1] + rest.first().map_or(0., |p| p * state[state.len() - 1])
    }

    fn filter(&self, y: &[f64], seed: &[f64], record: bool) -> Filter {
        let mut state =
            Vector::from_iterator(seed.len(), seed.iter().map(|&x| transform(x, self.power)));
        let mut next = Vector::zeros(state.len());
        let mut fitted = Vec::new();
        let mut errors = Vec::new();
        let mut squares = Vec::with_capacity(y.len());
        // Purely additive fits only need the sum of the active coordinates.
        let additive = self.obs.iter().all(|&x| x == 0. || x == 1.).then(|| {
            self.obs
                .iter()
                .enumerate()
                .filter_map(|(i, &x)| (x == 1.).then_some(i))
                .collect::<Vec<_>>()
        });
        for &observed in y {
            let pred = match &additive {
                Some(indices) => indices.iter().map(|&j| state[j]).sum::<f64>(),
                None => self.projection(&state),
            };
            let e = transform(observed, self.power) - pred;
            squares.push(e * e);
            if record {
                fitted.push(inverse(pred, self.power));
                errors.push(e);
            }
            next.gemv(1., &self.transition, &state, 0.);
            next.axpy(e, &self.gain, 1.);
            std::mem::swap(&mut state, &mut next);
        }
        Filter {
            state,
            fitted,
            errors,
            ss: pairwise(&squares),
        }
    }

    // With unit observation weights the level, slope and harmonics
    // form a linear system. Pivoted QR avoids the platform-dependent
    // final SVD rotations for full-rank designs. For rank deficiency
    // or estimated observation weights retain the minimum-norm solve.
    fn initial_state(&self, design: Matrix<f64>, innovations: &Vector<f64>) -> Vec<f64> {
        let n = design.ncols();
        if design.nrows() >= n && self.obs.iter().all(|&x| x == 0. || x == 1.) {
            let qr = design.clone().col_piv_qr();
            let r = qr.r();
            let limit = r[(0, 0)].abs() * design.nrows() as f64 * f64::EPSILON;
            if r.diagonal().iter().all(|x| x.abs() > limit) {
                let mut rhs = innovations.clone();
                qr.q_tr_mul(&mut rhs);
                if let Some(mut x) = r.solve_upper_triangular(&rhs.rows(0, n)) {
                    qr.p().inv_permute_rows(&mut x);
                    return x.as_slice().to_vec();
                }
            }
        }
        least_squares(design, innovations).0.as_slice().to_vec()
    }

    fn seed(&self, y: &[f64], lags: usize, period_one: bool) -> Vec<f64> {
        let dim = self.obs.len();
        let mut state = Vector::zeros(dim);
        let mut innovations = Vector::zeros(y.len());
        let mut design = Matrix::zeros(y.len(), dim - lags);
        let closed = self.closed_loop().transpose();
        let mut weights = self.obs.clone();
        for (t, &x) in y.iter().enumerate() {
            innovations[t] = transform(x, self.power) - self.obs.dot(&state);
            state = &self.transition * &state + &self.gain * innovations[t];
            for j in 0..dim - lags {
                design[(t, j)] = weights[j];
            }
            weights = &closed * weights;
        }
        // Period one duplicates the level column, while the sine column vanishes.
        // Solve the identifiable system and split the level for the minimum-norm seed.
        let mut initial = if period_one {
            let reduced = design.columns(0, dim - lags - 2).into_owned();
            let mut x = least_squares(reduced, &innovations).0.as_slice().to_vec();
            x[0] *= 0.5;
            x.extend_from_slice(&[x[0], 0.]);
            x
        } else {
            self.initial_state(design, &innovations)
        };
        initial.resize(dim, 0.);
        initial
            .into_iter()
            .map(|x| inverse_state(x, self.power))
            .collect()
    }
}
#[derive(Serialize, Deserialize)]
struct Memory {
    layout: Structure,
    seed: Vec<f64>,
    state: Vec<f64>,
    sigma: f64,
}

struct Candidate {
    layout: Structure,
    params: Vec<f64>,
    seed: Vec<f64>,
    filtered: Filter,
    cost: f64,
    aic: f64,
}

impl Structure {
    fn evaluate(&self, y: &[f64], params: Vec<f64>, seed: Vec<f64>, cost: f64) -> Candidate {
        let model = self.system(&params);
        let filtered = model.filter(y, &seed, true);
        let mut size = params.len() + seed.len();
        if model.power == Some(1.) {
            size -= 1;
        }
        if self.trend {
            if model.gain[1].abs() < 1e-8 {
                size -= 1;
            }
            if model.obs[1] == 1. {
                size -= 1;
            }
        }
        let aic = cost + 2. * size as f64;
        Candidate {
            layout: self.clone(),
            params,
            seed,
            filtered,
            cost,
            aic,
        }
    }
    fn fit(&self, y: &[f64]) -> Candidate {
        let (initial, scales) = self.initialization(y);
        let seed = self
            .system(&initial)
            .seed(y, self.ar + self.ma, self.periods == [(1, 1)]);
        let log_sum = if self.power {
            pairwise(&y.iter().map(|&x| pxfm::f_log(x)).collect::<Vec<_>>())
        } else {
            0.
        };
        let convert = |x: &[f64]| {
            x.iter()
                .zip(&scales)
                .map(|(x, s)| x * s)
                .collect::<Vec<_>>()
        };
        let x0 = initial.iter().zip(&scales).map(|(x, s)| x / s).collect();
        let (cost, solution) = simplex(x0, |x| {
            let model = self.system(&convert(x));
            if !self.admissible(&model) {
                return 1e20;
            }
            let ss = model.filter(y, &seed, false).ss;
            if !ss.is_finite() {
                return 1e20;
            }
            y.len() as f64 * pxfm::f_log(ss) - 2. * (model.power.unwrap_or(1.) - 1.) * log_sum
        });
        self.evaluate(y, convert(&solution), seed, cost)
    }
}

fn select(periods: Vec<(usize, usize)>, y: &[f64], auto: bool) -> Result<Candidate> {
    // A flat series is explained exactly by a level with no trend or innovations.
    if auto && y.iter().all(|v| *v == y[0]) {
        let cfg = Structure {
            periods,
            power: y[0] > 0.,
            trend: false,
            damped: false,
            ar: 0,
            ma: 0,
        };
        let (params, _) = cfg.initialization(y);
        let mut seed = vec![if cfg.power { 1. } else { 0. }; cfg.system(&params).obs.len()];
        seed[0] = y[0];
        return Ok(cfg.evaluate(y, params, seed, f64::NEG_INFINITY));
    }
    let mut best: Option<Candidate> = None;
    let positive = y.iter().all(|&x| x > 0.);
    for power in [true, false] {
        if (power && !positive) || (!auto && positive && !power) {
            continue;
        }
        for (trend, damped) in [(true, true), (true, false), (false, false)] {
            if !auto && (!trend || damped) {
                continue;
            }
            let mut cfg = Structure {
                periods: periods.clone(),
                power,
                trend,
                damped,
                ar: 0,
                ma: 0,
            };
            let mut candidate = cfg.fit(y);
            if auto && candidate.filtered.ss > 0. && candidate.filtered.ss.is_finite() {
                (cfg.ar, cfg.ma) = crate::sarima::stationary_order(&candidate.filtered.errors);
                if cfg.ar + cfg.ma > 0 {
                    let alternative = cfg.fit(y);
                    if alternative.aic < candidate.aic {
                        candidate = alternative;
                    }
                }
            }
            if best.as_ref().is_none_or(|b| candidate.aic < b.aic) {
                best = Some(candidate);
            }
        }
    }
    best.ok_or_else(|| "no stable TBATS specification".into())
}

pub(super) fn fit(spec: &Spec, y: &[f64], previous: Option<&State>) -> Result<Fit> {
    let fitted = if let Some(state) = previous {
        let old: Memory = bincode::deserialize(&state.payload).map_err(|e| e.to_string())?;
        let sys = old.layout.system(&state.params);
        let ss = sys.filter(y, &old.seed, false).ss;
        let mut cost = y.len() as f64 * pxfm::f_log(ss);
        if let Some(power) = sys.power {
            cost -= 2.
                * (power - 1.)
                * pairwise(&y.iter().map(|&x| pxfm::f_log(x)).collect::<Vec<_>>());
        }
        old.layout.evaluate(y, state.params.clone(), old.seed, cost)
    } else {
        let mut periods = spec.periods.clone();
        periods.sort_unstable();
        if periods.is_empty() {
            periods.push(1);
        }
        let mut detrended = y.to_owned();
        let pairs = periods
            .iter()
            .map(|&period| (period, harmonics(&mut detrended, period)))
            .collect();
        select(pairs, y, spec.kind == "AutoTBATS")?
    };
    let cfg = &fitted.layout;
    let selected = format!(
        "TBATS(boxcox={},trend={},damped={},arma=({},{}))",
        cfg.power, cfg.trend, cfg.damped, cfg.ar, cfg.ma
    );
    let levels = [cfg.power, cfg.trend, cfg.damped, cfg.ar + cfg.ma > 0]
        .map(|b| u8::from(b) as f64)
        .to_vec();
    let memory = Memory {
        layout: fitted.layout,
        seed: fitted.seed,
        state: fitted.filtered.state.as_slice().to_vec(),
        sigma: (fitted.filtered.ss / y.len() as f64).sqrt(),
    };
    let state = State {
        params: fitted.params,
        levels,
        selected,
        payload: bincode::serialize(&memory).map_err(|e| e.to_string())?,
        ..Default::default()
    };
    let mut result = Fit::new(y, state, fitted.filtered.fitted);
    result.aic = Some(fitted.aic);
    result.likelihood = Some(-0.5 * fitted.cost);
    Ok(result)
}

pub(super) fn predict(spec: &Spec, s: &State, h: usize) -> Result<Forecast> {
    let memory: Memory = bincode::deserialize(&s.payload).map_err(|e| e.to_string())?;
    let model = memory.layout.system(&s.params);
    let mut state = Vector::from_vec(memory.state);
    let mut impact = model.gain.clone();
    let mut variance = 1f64;
    let mut forecast = Forecast::new(vec![0.; h], 0.);
    let z: Vec<_> = spec
        .quantiles
        .iter()
        .map(|&q| crate::numerics::normal_quantile(q))
        .collect();
    forecast.quantiles = vec![vec![0.; h]; z.len()];
    let mut start = 1 + usize::from(memory.layout.trend);
    let mut cosines = Vec::new();
    for &(_, k) in &memory.layout.periods {
        cosines.extend(start..start + k);
        start += 2 * k;
    }
    for i in 0..h {
        let point = model.obs.dot(&state);
        let seasonal = cosines.iter().map(|&j| state[j]).sum::<f64>();
        forecast.point[i] = inverse(point, model.power);
        forecast.seasonal[i] = forecast.point[i] - inverse(point - seasonal, model.power);
        forecast.sd[i] = memory.sigma * variance.sqrt();
        for (level, quantile) in z.iter().zip(&mut forecast.quantiles) {
            quantile[i] = inverse(point + level * forecast.sd[i], model.power);
        }
        variance += model.obs.dot(&impact).powi(2);
        impact = &model.transition * impact;
        state = &model.transition * state;
    }
    Ok(forecast)
}

pub(super) fn simulate(s: &State, errors: &mut [f64], h: usize) -> Result<()> {
    let memory: Memory = bincode::deserialize(&s.payload).map_err(|e| e.to_string())?;
    let model = memory.layout.system(&s.params);
    let mut state = Vector::from_vec(memory.state);
    let mut base = Vec::with_capacity(h);
    for _ in 0..h {
        base.push(model.obs.dot(&state));
        state = &model.transition * state;
    }
    for path in errors.chunks_mut(h) {
        let mut shock = Vector::zeros(state.len());
        for (e, &point) in path.iter_mut().zip(&base) {
            let innovation = *e * memory.sigma / s.sigma.max(f64::EPSILON);
            let simulated = point + model.obs.dot(&shock) + innovation;
            *e = inverse(simulated, model.power) - inverse(point, model.power);
            shock = &model.transition * shock + &model.gain * innovation;
        }
    }
    Ok(())
}
