//! Exact Gaussian likelihood for low-order ARIMA regression.
//!
//! For ARMA(1,1) the innovations algorithm has a scalar variance recursion.
//! Whiten the response and each predictor together and profile the regression
//! coefficients and innovation scale out of the likelihood.
use crate::numerics::{golden, nelder_mead};
use crate::{Fit, Forecast, Result, Spec, State};
use anofox_forecast::utils::optimization::NelderMeadConfig;
use nalgebra::{DMatrix, DVector};

fn low_order(spec: &Spec) -> bool {
    spec.kind == "ARIMA"
        && spec.seasonal_order == [0; 3]
        && spec.order[0] <= 1
        && spec.order[2] <= 1
        && (spec.method == "ml" || (spec.order[0] == 0 && spec.order[2] == 0))
}

struct Regression {
    response: Vec<f64>,
    columns: Vec<Vec<f64>>,
    anchors: Vec<f64>,
}

fn difference(values: &[f64], d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = values.to_vec();
    let mut anchors = Vec::new();
    for _ in 0..d {
        anchors.push(v[v.len() - 1]);
        v = v.windows(2).map(|w| w[1] - w[0]).collect();
    }
    (v, anchors)
}

impl Regression {
    fn new(y: &[f64], x: &[Vec<f64>], d: usize) -> Self {
        let (response, anchors) = difference(y, d);
        let mut columns = Vec::new();
        if d == 0 {
            columns.push(vec![1.; y.len()]);
        }
        columns.extend(x.iter().map(|col| difference(col, d).0));
        Self {
            response,
            columns,
            anchors,
        }
    }

    fn fit(&self, phi: f64, theta: f64) -> Result<(f64, Vec<f64>)> {
        let n = self.response.len();
        let k = self.columns.len();
        let mut response = DVector::zeros(n);
        let mut design = DMatrix::zeros(n, k);
        let mut forecast = 0.;
        let mut xf = vec![0.; k];
        let mut variance = (1. + theta * theta + 2. * phi * theta) / (1. - phi * phi);
        let mut logdet = 0.;
        for i in 0..n {
            logdet += variance.ln();
            let scale = variance.sqrt();
            let error = self.response[i] - forecast;
            response[i] = error / scale;
            forecast = phi * self.response[i] + theta * error / variance;
            for (j, x) in self.columns.iter().enumerate() {
                let error = x[i] - xf[j];
                design[(i, j)] = error / scale;
                xf[j] = phi * x[i] + theta * error / variance;
            }
            variance = 1. + theta * theta * (1. - 1. / variance);
        }
        let coefficients = if k == 0 {
            DVector::zeros(0)
        } else {
            design
                .clone()
                .svd(true, true)
                .solve(&response, 1e-10)
                .map_err(str::to_string)?
        };
        let sse = (response - design * &coefficients).norm_squared();
        let loss = logdet + n as f64 * (sse / n as f64).max(1e-30).ln();
        Ok((loss, coefficients.as_slice().to_vec()))
    }

    fn optimize(&self, p: usize, q: usize) -> (f64, f64) {
        const LIMIT: f64 = 0.999999;
        let loss = |phi, theta| self.fit(phi, theta).map_or(f64::INFINITY, |v| v.0);
        match (p, q) {
            (0, 0) => (0., 0.),
            (1, 0) => (golden(-LIMIT, LIMIT, |a| loss(a, 0.)), 0.),
            (0, 1) => (0., golden(-LIMIT, LIMIT, |a| loss(0., a))),
            _ => {
                let mut best = (0., 0.);
                let mut score = loss(0., 0.);
                let config = NelderMeadConfig {
                    tolerance: 1e-12,
                    ..Default::default()
                };
                for start in [[0., 0.], [0.6, -0.8], [-0.6, 0.8]] {
                    let result = nelder_mead(
                        |v| loss(v[0], v[1]),
                        &start,
                        Some(&[(-LIMIT, LIMIT); 2]),
                        config,
                    );
                    let v = result.optimal_point;
                    let current = loss(v[0], v[1]);
                    if current < score {
                        best = (v[0], v[1]);
                        score = current;
                    }
                }
                best
            }
        }
    }
}

pub(super) fn fit(spec: &Spec, y: &[f64], x: &[Vec<f64>], old: Option<&State>) -> Result<Fit> {
    if !low_order(spec) {
        return crate::sarima::fit(spec, y, x, old);
    }
    let [p, d, q] = spec.order;
    let n = y.len().saturating_sub(d);
    let count = p + q + x.len() + usize::from(d == 0);
    if n <= count {
        return Err("ARIMA requires more observations than coefficients after differencing".into());
    }
    let reg = Regression::new(y, x, d);
    let (phi, theta, coefficients) = if let Some(state) = old {
        (
            if p == 0 { 0. } else { state.params[0] },
            if q == 0 { 0. } else { state.params[p] },
            state.params[p + q..]
                .iter()
                .chain(&state.coefficients)
                .copied()
                .collect(),
        )
    } else {
        let (phi, theta) = reg.optimize(p, q);
        (phi, theta, reg.fit(phi, theta)?.1)
    };
    let mut fitted = vec![f64::NAN; d];
    let mut variance = (1. + theta * theta + 2. * phi * theta) / (1. - phi * phi);
    let (mut forecast, mut logdet, mut sse) = (0., 0., 0.);
    for i in 0..n {
        let adjustment = reg
            .columns
            .iter()
            .zip(&coefficients)
            .map(|(x, b)| x[i] * b)
            .sum::<f64>();
        let value = reg.response[i] - adjustment;
        let innovation = value - forecast;
        fitted.push(y[d + i] - innovation);
        sse += innovation.powi(2) / variance;
        logdet += variance.ln();
        forecast = phi * value + theta * innovation / variance;
        variance = 1. + theta * theta * (1. - 1. / variance);
    }
    let mut params = vec![];
    if p == 1 {
        params.push(phi);
    }
    if q == 1 {
        params.push(theta);
    }
    if d == 0 {
        params.push(coefficients[0]);
    }
    let slopes = coefficients[usize::from(d == 0)..].to_vec();
    let mut anchors = reg.anchors;
    for (col, b) in x.iter().zip(&slopes) {
        for (a, v) in anchors.iter_mut().zip(difference(col, d).1) {
            *a -= b * v;
        }
    }
    let mut levels = vec![p as f64, d as f64, q as f64, 0., 0., 0., forecast, variance];
    levels.extend(anchors);
    let state = State {
        selected: format!("ARIMA({p},{d},{q})"),
        params,
        levels,
        coefficients: slopes,
        ..Default::default()
    };
    let mut fit = Fit::new(y, state, fitted);
    let df = if spec.method == "ml" { n } else { n - count };
    fit.state.sigma = (sse / df as f64).sqrt();
    if sse > 0. {
        let ll = -0.5 * (logdet + n as f64 * ((std::f64::consts::TAU * sse / n as f64).ln() + 1.));
        fit.likelihood = Some(ll);
        fit.aic = Some(2. * (count as f64 + 1. - ll));
    }
    Ok(fit)
}

pub(super) fn predict(spec: &Spec, state: &State, h: usize, x: &[Vec<f64>]) -> Result<Forecast> {
    let mut out = if low_order(spec) {
        predict_low_order(spec, state, h)
    } else {
        crate::sarima::predict(state, h)?
    };
    for i in 0..h {
        out.covariates[i] = x
            .iter()
            .zip(&state.coefficients)
            .map(|(series, b)| series[i] * b)
            .sum();
        out.point[i] += out.covariates[i];
    }
    Ok(out)
}

fn predict_low_order(spec: &Spec, s: &State, h: usize) -> Forecast {
    let [p, d, q] = spec.order;
    let phi = if p == 0 { 0. } else { s.params[0] };
    let theta = if q == 0 { 0. } else { s.params[p] };
    let mut forecast = s.levels[6];
    let mut anchors = s.levels[8..].to_vec();
    let mut out = Forecast::new(vec![0.; h], s.sigma);
    let mut impulse = vec![0.; d];
    let mut transient = vec![0.; d];
    let mut var = 0.;
    let mut response = 1.;
    let mut scale = 1.;
    for i in 0..h {
        let mut y = forecast;
        let mut effect = response;
        let mut extra = scale;
        if d == 0 {
            y += s.params[p + q];
        }
        for j in (0..d).rev() {
            anchors[j] += y;
            y = anchors[j];
            impulse[j] += effect;
            effect = impulse[j];
            transient[j] += extra;
            extra = transient[j];
        }
        out.point[i] = y;
        var += effect * effect;
        out.sd[i] *= (var + (s.levels[7] - 1.) * extra * extra).sqrt();
        response = phi * response + if i == 0 { theta } else { 0. };
        scale *= phi;
        forecast *= phi;
    }
    out
}

pub(super) fn propagate(path: &mut [f64], s: &State, period: usize) {
    let v = &s.params;
    let p = s.levels[0] as usize;
    let d = s.levels[1] as usize;
    let q = s.levels[2] as usize;
    let sp = s.levels[3] as usize;
    let sd = s.levels[4] as usize;
    let sq = s.levels[5] as usize;
    // Apply the multiplicative MA polynomials backwards, preserving unfiltered errors.
    let ma = &v[p..p + q];
    let seasonal_ma = &v[p + q + sp..p + q + sp + sq];
    for (coefs, lag) in [(ma, 1), (seasonal_ma, period)] {
        for i in (0..path.len()).rev() {
            for (j, &coef) in coefs.iter().enumerate().take(i / lag) {
                path[i] += coef * path[i - lag * (j + 1)];
            }
        }
    }
    for (coefs, lag) in [(&v[..p], 1), (&v[p + q..p + q + sp], period)] {
        for i in 0..path.len() {
            for (j, &coef) in coefs.iter().enumerate().take(i / lag) {
                path[i] += coef * path[i - lag * (j + 1)];
            }
        }
    }
    for _ in 0..d {
        crate::numerics::integrate(path, 1);
    }
    for _ in 0..sd {
        crate::numerics::integrate(path, period);
    }
}
