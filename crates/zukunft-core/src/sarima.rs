//! Gaussian ARIMA with multiplicative seasonal factors, joint regression
//! terms and stepwise order search. Search conventions follow StatsForecast
//! 2.1.1 arima.py and arima.cpp (Apache-2.0).
mod filter;
mod optimize;
mod search;

use crate::{Fit, Forecast, Result, Spec, State};
use filter::Filter;
use nalgebra::{DMatrix, DVector};
use optimize::bfgs;

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct Order {
    regular: [usize; 3],
    seasonal: [usize; 3],
    period: usize,
    constant: bool,
}

fn transform(ar: &mut [f64]) {
    for r in ar.iter_mut() {
        *r = r.tanh();
    }
    let mut previous = ar.to_vec();
    for j in 1..ar.len() {
        for i in 0..j {
            ar[i] -= ar[j] * previous[j - 1 - i];
        }
        previous[..j].copy_from_slice(&ar[..j]);
    }
}

/// Invert the partial autocorrelation recursion, rejecting nonstationary starts.
fn invert(ar: &mut [f64]) -> bool {
    let mut previous = ar.to_vec();
    for j in (0..ar.len()).rev() {
        let r = ar[j];
        if r.abs() >= 1. || !r.is_finite() {
            return false;
        }
        for i in 0..j {
            ar[i] = (ar[i] + r * previous[j - 1 - i]) / (1. - r * r);
        }
        previous[..j].copy_from_slice(&ar[..j]);
        ar[j] = r.atanh();
    }
    true
}

fn valid_roots(poly: &[f64], sign: f64) -> bool {
    if !poly.iter().skip(1).any(|x| x.abs() > 1e-8) {
        return true;
    }
    let mut scaled = poly
        .iter()
        .enumerate()
        .map(|(i, &x)| x * sign * 1.01_f64.powi((i + 1) as i32))
        .collect::<Vec<_>>();
    invert(&mut scaled)
}

fn multiply(regular: &[f64], seasonal: &[f64], period: usize, sign: f64) -> Vec<f64> {
    let mut poly = vec![0.; regular.len() + seasonal.len() * period];
    poly[..regular.len()].copy_from_slice(regular);
    for (j, &season) in seasonal.iter().enumerate() {
        let lag = (j + 1) * period;
        poly[lag - 1] += season;
        for (i, &v) in regular.iter().enumerate() {
            poly[lag + i] += sign * v * season;
        }
    }
    poly
}

impl Order {
    fn terms(&self) -> usize {
        self.regular[0] + self.regular[2] + self.seasonal[0] + self.seasonal[2]
    }
    fn integrated(&self) -> usize {
        self.regular[1] + self.seasonal[1]
    }
    fn delta(&self) -> Vec<f64> {
        let mut polynomial = vec![1.];
        for (lag, d) in [(1, self.regular[1]), (self.period, self.seasonal[1])] {
            for _ in 0..d {
                let n = polynomial.len();
                polynomial.resize(n + lag, 0.);
                for i in (0..n).rev() {
                    polynomial[i + lag] -= polynomial[i];
                }
            }
        }
        polynomial[1..].iter().map(|x| -x).collect()
    }
    fn adjust(&self, params: &mut [f64], inverse: bool) -> bool {
        let p = self.regular[0];
        let offset = p + self.regular[2];
        let (first, second) = params.split_at_mut(offset);
        for ar in [&mut first[..p], &mut second[..self.seasonal[0]]] {
            if inverse {
                if !invert(ar) {
                    return false;
                }
            } else {
                transform(ar);
            }
        }
        true
    }
    fn polynomials(&self, params: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let [p, _, q] = self.regular;
        let [sp, _, sq] = self.seasonal;
        let ar = multiply(&params[..p], &params[p + q..p + q + sp], self.period, -1.);
        let ma = multiply(
            &params[p..p + q],
            &params[p + q + sp..p + q + sp + sq],
            self.period,
            1.,
        );
        (ar, ma)
    }
}

fn difference(values: &[f64], delta: &[f64]) -> Vec<f64> {
    let n = delta.len();
    values
        .windows(n + 1)
        .map(|w| {
            w[n] - w[..n]
                .iter()
                .rev()
                .zip(delta)
                .map(|(v, d)| v * d)
                .sum::<f64>()
        })
        .collect()
}

fn css(y: &[f64], ar: &[f64], ma: &[f64]) -> f64 {
    let mut errors = vec![0.; y.len()];
    let mut ss = 0.;
    for i in ar.len()..y.len() {
        let mut e = y[i];
        for (j, &b) in ar.iter().enumerate() {
            e -= b * y[i - 1 - j];
        }
        for (j, &b) in ma.iter().enumerate().take(i - ar.len()) {
            e -= b * errors[i - 1 - j];
        }
        errors[i] = e;
        ss += e * e;
    }
    0.5 * (ss / ((y.len() - ar.len()) as f64)).ln()
}

struct History<'a> {
    values: &'a [f64],
    x: &'a [Vec<f64>],
    y: Vec<f64>,
    columns: Vec<Vec<f64>>,
    delta: Vec<f64>,
    drift: Vec<f64>,
}

fn regress(y: &[f64], x: &[Vec<f64>]) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    if x.len() == 1 {
        let d = x[0].iter().map(|v| v * v).sum::<f64>();
        return vec![y.iter().zip(&x[0]).map(|(v, c)| v * c).sum::<f64>() / d.max(f64::EPSILON)];
    }
    let a = DMatrix::from_fn(y.len(), x.len(), |i, j| x[j][i]);
    a.svd(true, true)
        .solve(&DVector::from_column_slice(y), 1e-10)
        .map_or_else(|_| vec![0.; x.len()], |r| r.as_slice().to_vec())
}

fn residuals(y: &[f64], x: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let mut result = y.to_vec();
    for (column, &scale) in x.iter().zip(b) {
        for (obs, v) in result.iter_mut().zip(column) {
            *obs -= scale * v;
        }
    }
    result
}

impl<'a> History<'a> {
    fn new(values: &'a [f64], x: &'a [Vec<f64>], order: Order) -> Self {
        let delta = order.delta();
        let y = difference(values, &delta);
        let drift = if order.integrated() > 0 {
            (1..=values.len()).map(|i| i as f64).collect()
        } else {
            vec![1.; values.len()]
        };
        let columns = std::iter::once(&drift)
            .chain(x)
            .map(|col| difference(col, &delta))
            .collect();
        Self {
            values,
            x,
            y,
            drift,
            columns,
            delta,
        }
    }

    fn estimate(
        &self,
        order: Order,
        old: Option<&State>,
        automatic: bool,
        ml: bool,
    ) -> Option<(Fit, f64)> {
        let n = self.y.len();
        let terms = order.terms();
        let x = &self.columns[usize::from(!order.constant)..];
        let k = terms + x.len() + 1;
        if n < k || n <= order.regular[0] + order.period * order.seasonal[0] {
            return None;
        }
        let mut selection_loss = None;
        let mut params = if let Some(s) = old {
            [s.params.as_slice(), s.coefficients.as_slice()].concat()
        } else {
            let mut initial = vec![0.; terms];
            initial.extend(regress(&self.y, x));
            if terms > 0 {
                let conditional = bfgs(&initial, |v| {
                    let (ar, ma) = order.polynomials(v);
                    let obs = residuals(&self.y, x, &v[terms..]);
                    css(&obs, &ar, &ma)
                });
                let mut start = conditional;
                if !order.adjust(&mut start, true) {
                    start.clone_from(&initial);
                }
                // Compare diffuse initialization against the fixed-origin
                // likelihood. StatsForecast starts with diffuse lags and
                // resets the stationary block on subsequent ML evaluations.
                let extra = self.delta.len();
                let mut zero_y = self.y.clone();
                let mut zero_x = x.to_vec();
                if !ml && extra > 0 {
                    let head = |col: &[f64]| {
                        (0..extra)
                            .map(|i| {
                                col[i]
                                    - col[..i]
                                        .iter()
                                        .rev()
                                        .zip(&self.delta)
                                        .map(|(v, d)| v * d)
                                        .sum::<f64>()
                            })
                            .collect::<Vec<_>>()
                    };
                    zero_y.splice(..0, head(self.values));
                    for (dst, col) in zero_x.iter_mut().zip(
                        std::iter::once(&self.drift)
                            .chain(self.x)
                            .skip(usize::from(!order.constant)),
                    ) {
                        dst.splice(..0, head(col));
                    }
                }
                let likelihood = |trial: &[f64], full: bool| {
                    let mut coefficients = trial.to_vec();
                    order.adjust(&mut coefficients, false);
                    let (ar, ma) = order.polynomials(&coefficients);
                    let obs = if full {
                        residuals(&zero_y, &zero_x, &coefficients[terms..])
                    } else {
                        residuals(&self.y, x, &coefficients[terms..])
                    };
                    Filter::new(ar, ma)
                        .and_then(|mut model| model.likelihood(&obs, None))
                        .map_or(f64::INFINITY, |t| t.0)
                };
                let mut fitted =
                    if ml || extra == 0 || likelihood(&start, true) < likelihood(&start, false) {
                        let objective = |trial: &[f64]| likelihood(trial, true);
                        let mut values = bfgs(&start, objective);
                        let mut loss = objective(&values);
                        // Near a unit root the conditional fit can leave the
                        // intercept poorly identified. For fixed stationary
                        // orders, also optimize from OLS with zero ARMA terms
                        // when it gives a better initial Gaussian likelihood.
                        if !automatic && extra == 0 && objective(&initial) < objective(&start) {
                            let alternate = bfgs(&initial, objective);
                            let alternative_loss = objective(&alternate);
                            if alternative_loss < loss {
                                values = alternate;
                                loss = alternative_loss;
                            }
                        }
                        selection_loss = Some(loss);
                        values
                    } else {
                        start
                    };
                order.adjust(&mut fitted, false);
                fitted
            } else {
                initial
            }
        };
        let (ar, ma) = order.polynomials(&params);
        if automatic && (!valid_roots(&ar, 1.) || !valid_roots(&ma, -1.)) {
            return None;
        }
        let mut filter = Filter::new(ar, ma)?;
        let adjusted = residuals(&self.y, x, &params[terms..]);
        let coefficients = params.split_off(terms + usize::from(order.constant));
        let mut history = residuals(self.values, self.x, &coefficients);
        if order.constant {
            for (v, t) in history.iter_mut().zip(&self.drift) {
                *v -= params[terms] * t;
            }
        }
        let mut errors = Vec::with_capacity(self.values.len());
        if !ml {
            filter.initialize(&history, &self.delta, &mut errors)?;
        }
        let extra = errors.iter().map(|e| e * e).sum::<f64>();
        let (loss, ss) = filter.likelihood(&adjusted, Some(&mut errors))?;
        filter.anchors(self.delta.clone(), &history);
        let mut fitted = vec![f64::NAN; self.values.len() - errors.len()];
        fitted.extend(
            self.values[fitted.len()..]
                .iter()
                .zip(errors)
                .map(|(y, e)| y - e),
        );
        let [p, d, q] = order.regular;
        let [sp, sd, sq] = order.seasonal;
        let selected = if order.seasonal == [0; 3] {
            format!("ARIMA({p},{d},{q})")
        } else {
            format!("SARIMA({p},{d},{q})({sp},{sd},{sq})[{}]", order.period)
        };
        let state = State {
            selected,
            levels: order
                .regular
                .into_iter()
                .chain(order.seasonal)
                .map(|v| v as f64)
                .collect(),
            params,
            coefficients,
            payload: bincode::serialize(&filter).ok()?,
            ..Default::default()
        };
        let mut fit = Fit::new(self.values, state, fitted);
        let ll = -(n as f64)
            * (selection_loss.unwrap_or(loss) + 0.5 * (1. + std::f64::consts::TAU.ln()));
        let aic = 2. * (k as f64 - ll);
        let denom = n as f64 - k as f64 - 1.;
        let score = if denom > 0. {
            aic + 2. * (k * (k + 1)) as f64 / denom
        } else {
            f64::INFINITY
        };
        fit.likelihood = Some(ll);
        fit.aic = Some(aic);
        let df = if ml { n } else { n - k + 1 };
        fit.state.sigma = ((ss + extra) / df as f64).sqrt();
        Some((fit, score))
    }
}

pub(super) fn stationary_order(y: &[f64]) -> (usize, usize) {
    let spec = Spec {
        max_models: 94,
        ..Default::default()
    };
    search::automatic(&spec, y, &[], true)
        .map(|fit| (fit.state.levels[0] as usize, fit.state.levels[2] as usize))
        .unwrap_or_default()
}

pub fn fit(spec: &Spec, y: &[f64], x: &[Vec<f64>], old: Option<&State>) -> Result<Fit> {
    let mut order = Order {
        regular: spec.order,
        seasonal: spec.seasonal_order,
        period: spec.period(),
        constant: spec.order[1] == 0 && spec.seasonal_order[1] == 0,
    };
    if let Some(s) = old {
        for j in 0..3 {
            order.regular[j] = s.levels[j] as usize;
            order.seasonal[j] = s.levels[j + 3] as usize;
        }
        order.constant = s.params.len() > order.terms();
    } else if spec.kind == "AutoARIMA" {
        return search::automatic(spec, y, x, false);
    }
    if order
        .regular
        .iter()
        .chain(&order.seasonal)
        .any(|&v| v >= y.len())
        || order.seasonal.iter().any(|&v| v > y.len() / order.period)
        || order.regular[1] + order.period * order.seasonal[1] >= y.len()
    {
        return Err("ARIMA order requires more training observations".into());
    }
    History::new(y, x, order)
        .estimate(order, old, false, spec.method == "ml")
        .map(|v| v.0)
        .ok_or("ARIMA requires more observations than coefficients".into())
}

pub fn predict(s: &State, h: usize) -> Result<Forecast> {
    let filter: Filter = bincode::deserialize(&s.payload).map_err(|e| e.to_string())?;
    let mut out = Forecast::new(vec![0.; h], s.sigma);
    filter.forecast(&mut out.point, &mut out.sd);
    let terms = (s.levels[0] + s.levels[2] + s.levels[3] + s.levels[5]) as usize;
    if let Some(&v) = s.params.get(terms) {
        for (i, forecast) in out.point.iter_mut().enumerate() {
            *forecast += if s.levels[1] + s.levels[4] > 0. {
                v * (s.n + i + 1) as f64
            } else {
                v
            };
        }
    }
    Ok(out)
}
