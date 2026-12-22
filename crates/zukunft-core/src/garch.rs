//! ARCH/GARCH with StatsForecast's conditional likelihood and seeded path convention.
use crate::{Fit, Forecast, Result, Spec, State};
use rand_mt::Mt;
use slsqp_rssl::{fmin_slsqp, Constraint};

/// Local equivalent of NumPy's legacy RandomState.randn. Each fit and prediction
/// restarts the stream so group ordering cannot affect another series.
fn innovations() -> impl Iterator<Item = f64> {
    let mut mt = Mt::new(1);
    let mut uniform = move || {
        let a = (mt.next_u32() >> 5) as f64;
        let b = (mt.next_u32() >> 6) as f64;
        (a * 67108864. + b) / 9007199254740992.
    };
    std::iter::from_fn(move || loop {
        let u = 2. * uniform() - 1.;
        let v = 2. * uniform() - 1.;
        let r = u * u + v * v;
        if r < 1. && r > 0. {
            let f = (-2. * r.ln() / r).sqrt();
            return Some([v * f, u * f]);
        }
    })
    .flatten()
}

// The reference's scalar recursion uses FMA on AArch64. Portable x86 wheels
// use two separate operations even on processors that support FMA.
fn accumulate(a: f64, b: f64, total: f64) -> f64 {
    if cfg!(target_arch = "aarch64") {
        a.mul_add(b, total)
    } else {
        total + a * b
    }
}

fn variance(params: &[f64], y: &[f64], v: &[f64]) -> f64 {
    let (a, b) = params[1..].split_at(y.len());
    let shocks: f64 = a
        .iter()
        .rev()
        .zip(y)
        .fold(0., |sum, (a, x)| accumulate(a * x, *x, sum));
    let memory: f64 = b
        .iter()
        .rev()
        .zip(v)
        .fold(0., |sum, (b, x)| accumulate(*b, *x, sum));
    params[0] + shocks + memory
}

// Match Eigen's two-packet reduction. Even a one-bit difference in the initial
// variance can change the finite-difference gradient used by SLSQP.
fn packet_reduce(y: &[f64], add: impl Fn(f64, f64) -> f64) -> f64 {
    let mut lanes = [0.; 4];
    let (chunks, tail) = y.as_chunks::<4>();
    for chunk in chunks {
        for (total, x) in lanes.iter_mut().zip(chunk) {
            *total = add(*total, *x);
        }
    }
    let mut pair = [lanes[0] + lanes[2], lanes[1] + lanes[3]];
    if tail.len() >= 2 {
        pair[0] = add(pair[0], tail[0]);
        pair[1] = add(pair[1], tail[1]);
    }
    let total = pair[0] + pair[1];
    if tail.len() % 2 == 1 {
        add(total, tail[tail.len() - 1])
    } else {
        total
    }
}

fn packet_sum(y: &[f64]) -> f64 {
    packet_reduce(y, |total, x| total + x)
}

fn initial_variance(y: &[f64]) -> f64 {
    let center = packet_sum(y) / y.len() as f64;
    packet_reduce(y, |total, x| {
        let delta = x - center;
        // The Linux AArch64 StatsForecast wheel contracts Eigen's multiply
        // and addition. The Apple Silicon build rounds the square first.
        if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
            delta.mul_add(delta, total)
        } else {
            total + delta * delta
        }
    }) / y.len() as f64
}

/// The first element is the intercept. The aligned pairs start at index two.
pub fn stationarity(x: &[f64]) -> f64 {
    let weights = &x[1..];
    if weights.len() < 3 {
        return 1. - weights.iter().sum::<f64>();
    }
    let rest = &weights[1..];
    let (pairs, tail) = rest.split_at(rest.len() & !1);
    1. - (weights[0] + packet_sum(pairs) + tail.iter().sum::<f64>())
}

/// Shared likelihood for standalone Rust fitting and the extension's SciPy solver.
pub struct Likelihood {
    y: Vec<f64>,
    squares: Vec<f64>,
    initial: f64,
    p: usize,
    q: usize,
}

impl Likelihood {
    pub fn new(y: &[f64], p: usize, q: usize) -> Result<Self> {
        if p == 0 || y.len() <= p.max(q) || !y.iter().all(|v| v.is_finite()) {
            return Err(
                "ARCH and GARCH require p > 0 and more finite observations than max(p, q)".into(),
            );
        }
        let mean = crate::numerics::mean(y);
        let squares: Vec<_> = y.iter().map(|x| (x - mean).powi(2)).collect();
        let initial = initial_variance(y);
        Ok(Self {
            y: y.to_owned(),
            squares,
            initial,
            p,
            q,
        })
    }
    pub fn loss(&self, params: &[f64]) -> f64 {
        self.evaluate(params, &mut vec![self.initial; self.y.len()])
    }
    fn evaluate(&self, params: &[f64], v: &mut [f64]) -> f64 {
        let mut nll = 0.;
        let (p, q) = (self.p, self.q);
        for k in p.max(q)..self.y.len() {
            v[k] = variance(params, &self.y[k - p..k], &v[k - q..k]);
            nll += 0.5 * (std::f64::consts::TAU.ln() + v[k].ln() + self.squares[k] / v[k]);
        }
        nll
    }
}

pub(super) fn fit(spec: &Spec, y: &[f64], previous: Option<&State>) -> Result<Fit> {
    let [p, _, q] = spec.order;
    let model = Likelihood::new(y, p, q)?;
    let params = if let Some(s) = previous {
        s.params.clone()
    } else {
        let constraint = Constraint::Ineq(Box::new(stationarity));
        let size = 1 + p + q;
        let mut scratch = vec![model.initial; y.len()];
        let work = std::cell::RefCell::new(scratch.as_mut_slice());
        fmin_slsqp(
            |x| model.evaluate(x, &mut work.borrow_mut()),
            &vec![0.1; size],
            &vec![(1e-8, 1e12); size],
            vec![constraint],
            100,
            1e-6,
            None,
        )
        .x
    };
    let mut v = vec![model.initial; y.len()];
    let nll = model.evaluate(&params, &mut v);
    let mut fitted = vec![f64::NAN; p];
    fitted.extend(
        v[p..]
            .iter()
            .zip(innovations())
            .map(|(var, z)| var.sqrt() * z),
    );
    let state = State {
        selected: spec.kind.clone(),
        params,
        levels: [&y[y.len() - p..], &v[y.len() - q..]].concat(),
        ..Default::default()
    };
    let mut result = Fit::new(y, state, fitted);
    result.likelihood = Some(-nll);
    result.aic = Some(2. * (nll + (p + q + 1) as f64));
    Ok(result)
}

fn path(spec: &Spec, s: &State, shocks: impl Iterator<Item = f64>, h: usize) -> Forecast {
    let [p, _, q] = spec.order;
    let mut y = Vec::with_capacity(h + p);
    let mut v = Vec::with_capacity(h + q);
    y.extend_from_slice(&s.levels[..p]);
    v.extend_from_slice(&s.levels[p..]);
    for (i, z) in shocks.take(h).enumerate() {
        let var = variance(&s.params, &y[i..i + p], &v[i..i + q]);
        y.push(z * var.sqrt());
        v.push(var);
    }
    // StatsForecast's native bounds multiply the Gaussian quantile by
    // sigma². Only the innovation itself uses its square root.
    let mut result = Forecast::new(y.split_off(p), 0.);
    result.sd = v.split_off(q);
    result
}

pub(super) fn predict(spec: &Spec, s: &State, h: usize) -> Forecast {
    path(spec, s, innovations(), h)
}

pub(super) fn simulate(spec: &Spec, s: &State, errors: &mut [f64]) {
    let h = spec.horizon;
    let point = predict(spec, s, h).point;
    for block in errors.chunks_mut(h) {
        let draws = path(
            spec,
            s,
            block.iter().map(|e| e / s.sigma.max(f64::EPSILON)),
            h,
        );
        for ((error, value), base) in block.iter_mut().zip(draws.point).zip(&point) {
            *error = value - base;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{initial_variance, innovations, variance};

    // StatsForecast 2.1.1 garch_sigma2, evaluated on the native wheels.
    #[test]
    fn odd_length_history_includes_the_scalar_remainder() {
        let history = [0.2, -0.3, 0.4, -0.5, 0.2, -0.3, 0.4, -0.5, 0.2, -0.3, 0.4];
        let expected = if cfg!(all(target_arch = "aarch64", target_os = "linux")) {
            0.12446280991735538
        } else {
            0.1244628099173554
        };

        assert_eq!(initial_variance(&history), expected);
    }

    #[test]
    fn variance_recursion_matches_native_rounding() {
        let expected = if cfg!(target_arch = "aarch64") {
            0.5189999999999999
        } else {
            0.519
        };

        let actual = variance(&[0.1, 0.2, 0.3], &[-0.3, 1.4], &[]);

        assert_eq!(actual, expected);
    }

    #[test]
    fn seeded_innovations_preserve_gaussian_pair_order() {
        let expected = [1.6243453636632417, -0.6117564136500754, -0.5281717522634557];
        let mut draws = innovations();

        for value in expected {
            let draw = draws.next().unwrap();
            assert!((draw - value).abs() < 1e-14, "{draw} != {value}");
        }
    }
}
