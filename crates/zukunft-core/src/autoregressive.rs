//! Least-squares regression on target lags and known covariates.
use crate::{Fit, Forecast, Result, Spec, State};
use nalgebra::{DMatrix, DVector};

fn regress(y: &[f64], x: &[Vec<f64>]) -> Result<Vec<f64>> {
    let a = DMatrix::from_fn(
        y.len(),
        x.len() + 1,
        |i, j| if j == 0 { 1. } else { x[j - 1][i] },
    );
    let target = DVector::from_column_slice(y);
    let params = a
        .svd(true, true)
        .solve(&target, 1e-10)
        .map_err(|e| e.to_string())?;
    Ok(params.iter().copied().collect())
}

fn contribution(x: &[Vec<f64>], coefficients: &[f64], i: usize) -> f64 {
    x.iter()
        .zip(coefficients)
        .map(|(series, b)| series[i] * b)
        .sum()
}

pub(super) fn fit(spec: &Spec, y: &[f64], x: &[Vec<f64>], old: Option<&State>) -> Result<Fit> {
    let p = *spec
        .lags
        .iter()
        .max()
        .ok_or("specify autoregressive lags")?;
    if p >= y.len() {
        return Err("lags must be shorter than the training history".into());
    }
    let mut cols: Vec<Vec<_>> = spec
        .lags
        .iter()
        .map(|k| y[p - *k..y.len() - *k].to_vec())
        .collect();
    cols.extend(x.iter().map(|v| v[p..].to_vec()));
    let params = if let Some(s) = old {
        s.params.clone()
    } else {
        regress(&y[p..], &cols)?
    };
    let mut fitted = vec![f64::NAN; p];
    fitted.extend((0..y.len() - p).map(|i| params[0] + contribution(&cols, &params[1..], i)));
    let state = State {
        selected: spec.kind.clone(),
        levels: y[y.len() - p..].to_vec(),
        coefficients: params[1 + spec.lags.len()..].to_vec(),
        params,
        ..Default::default()
    };
    Ok(Fit::new(y, state, fitted))
}

pub(super) fn predict(spec: &Spec, s: &State, h: usize, x: &[Vec<f64>]) -> Forecast {
    let mut history = s.levels.clone();
    let mut out = Forecast::new(vec![0.; h], s.sigma);
    let mut impulse = vec![1.];
    let mut variance = 1.;
    for i in 0..h {
        let mut v = s.params[0];
        let mut response = 0.;
        for (&lag, &coef) in spec.lags.iter().zip(&s.params[1..]) {
            v += coef * history[history.len() - lag];
            if lag <= i + 1 {
                response += coef * impulse[i + 1 - lag];
            }
        }
        out.covariates[i] = contribution(x, &s.coefficients, i);
        out.point[i] = v + out.covariates[i];
        history.push(out.point[i]);
        out.sd[i] *= f64::sqrt(variance);
        impulse.push(response);
        variance += response * response;
    }
    out
}

pub(super) fn propagate(spec: &Spec, s: &State, path: &mut [f64]) {
    for i in 0..path.len() {
        for (&lag, &coef) in spec.lags.iter().zip(&s.params[1..]) {
            if lag <= i {
                path[i] += coef * path[i - lag];
            }
        }
    }
}
