//! Model-specific fitting and state restoration over the Rust numerical backends.
use crate::ets::fit as ets;
use crate::{Fit, Forecast, Result, Spec, State};
use nalgebra::{DMatrix, DVector};

fn msg(e: impl std::fmt::Display) -> String {
    e.to_string()
}

fn regress(y: &[f64], x: &[Vec<f64>]) -> Result<Vec<f64>> {
    let a = DMatrix::from_fn(
        y.len(),
        x.len() + 1,
        |i, j| if j == 0 { 1. } else { x[j - 1][i] },
    );
    let target = DVector::from_column_slice(y);
    let params = a.svd(true, true).solve(&target, 1e-10).map_err(msg)?;
    Ok(params.iter().copied().collect())
}

fn contribution(x: &[Vec<f64>], coefficients: &[f64], i: usize) -> f64 {
    x.iter()
        .zip(coefficients)
        .map(|(series, b)| series[i] * b)
        .sum()
}

fn autoregression(spec: &Spec, y: &[f64], x: &[Vec<f64>], old: Option<&State>) -> Result<Fit> {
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

fn predict_ar(spec: &Spec, s: &State, h: usize, x: &[Vec<f64>]) -> Forecast {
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
        out.point[i] = v;
        history.push(v + contribution(x, &s.coefficients, i));
        out.sd[i] *= f64::sqrt(variance);
        impulse.push(response);
        variance += response * response;
    }
    out
}

pub(super) fn fit(spec: &Spec, y: &[f64], x: &[Vec<f64>], previous: Option<&State>) -> Result<Fit> {
    if crate::arima::supported(spec) {
        return crate::arima::fit(spec, y, x, previous);
    }
    if matches!(spec.kind.as_str(), "AutoARIMA" | "ARIMA") {
        return crate::sarima::fit(spec, y, x, previous);
    }
    if spec.kind == "AutoRegressive" {
        return autoregression(spec, y, x, previous);
    }
    if !x.is_empty() {
        return Err("this model does not accept known regressors".into());
    }
    match spec.kind.as_str() {
        "Holt" | "HoltWinters" | "AutoETS" => ets(spec, y, previous),
        "MSTL" => crate::mstl::fit(spec, y, previous),
        "Theta" | "AutoTheta" => crate::theta::fit(spec, y, previous),
        "MFLES" | "AutoMFLES" => crate::mfles::fit(spec, y, previous),
        "TBATS" | "AutoTBATS" => crate::tbats::fit(spec, y, previous),
        _ => Err("invalid model family".into()),
    }
}

pub(super) fn predict(spec: &Spec, s: &State, h: usize, x: &[Vec<f64>]) -> Result<Forecast> {
    let mut out = match spec.kind.as_str() {
        "ARIMA" if crate::arima::supported(spec) => crate::arima::predict(spec, s, h),
        "AutoRegressive" => predict_ar(spec, s, h, x),
        "Holt" | "HoltWinters" | "AutoETS" | "MSTL" => {
            let mut f = crate::ets::predict(spec, s, h);
            for season in &s.seasonals {
                for i in 0..h {
                    f.point[i] += season[i % season.len()];
                    f.seasonal[i] += season[i % season.len()];
                }
            }
            f
        }
        "ARIMA" | "AutoARIMA" => crate::sarima::predict(s, h)?,
        "Theta" | "AutoTheta" => crate::theta::predict(s, h, &spec.quantiles),
        "MFLES" | "AutoMFLES" => crate::mfles::predict(s, h)?,
        "TBATS" | "AutoTBATS" => crate::tbats::predict(spec, s, h)?,
        _ => return Err("invalid statistical state".into()),
    };
    for i in 0..h {
        out.covariates[i] = contribution(x, &s.coefficients, i);
        out.point[i] += out.covariates[i];
    }
    Ok(out)
}
