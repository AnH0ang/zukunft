//! Least-squares trends indexed by the number of steps since the first observation.
use crate::{Fit, Forecast, Result, Spec, State};
use nalgebra::{DMatrix, DMatrixView, DVector};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
struct Regression {
    // Keep the original time scaling and knots when updating without a refit.
    span: f64,
    next: f64,
    // D^-1 V^T for the thin SVD of the design. Its squared action on a
    // future row is the leverage term in the prediction variance.
    factor: Vec<f64>,
}

impl Regression {
    fn restore(state: &State, p: usize, regressors: usize) -> Result<Self> {
        let fit: Self = bincode::deserialize(&state.payload).map_err(|e| e.to_string())?;
        if state.params.len() != p
            || state.coefficients.len() != regressors
            || fit.factor.len() != p * p
        {
            return Err("regression terms differ from fitted state".into());
        }
        Ok(fit)
    }
}

fn polynomial(row: &mut [f64], t: f64, intercept: bool) {
    // Center powers on [-1, 1] unless the trend must pass through the origin.
    let (x, mut power) = if intercept { (2. * t - 1., 1.) } else { (t, t) };
    for value in row {
        *value = power;
        power *= x;
    }
}

fn spline(row: &mut [f64], t: f64, spec: &Spec) {
    let segments = spec.n_knots - 1;
    let position = t * segments as f64;
    let bounded = position.clamp(0., segments as f64);
    let left = (bounded as usize).min(segments - 1);
    let delta = position - bounded;
    let offset = bounded - left as f64;
    // Cox-de Boor recursion with unit knot spacing. Only degree + 1
    // consecutive basis functions are nonzero on any one segment.
    let basis = &mut row[left..=left + spec.degree];
    basis[0] = 1.;
    for k in 1..=spec.degree {
        let u = offset
            + match spec.extrapolation.as_str() {
                "continue" => delta,
                // The derivative of a degree-k basis is the difference of two
                // degree-(k-1) bases. Add delta times this at the final step.
                "linear" if k == spec.degree => k as f64 * delta,
                _ => 0.,
            };
        let mut carry = 0.;
        for (j, value) in basis[..k].iter_mut().enumerate() {
            let weight = (j as f64 + 1. - u) / k as f64;
            let next = (1. - weight) * *value;
            *value = carry + weight * *value;
            carry = next;
        }
        basis[k] = carry;
    }
}

fn width(spec: &Spec, regressors: usize) -> Result<usize> {
    let extra = if spec.kind == "SplineTrend" {
        if spec.n_knots < 2 || spec.degree == 0 {
            return Err("a spline needs at least two knots and positive degree".into());
        }
        spec.n_knots - 1
    } else {
        usize::from(spec.with_intercept)
    };
    spec.degree
        .checked_add(extra)
        .and_then(|n| n.checked_add(regressors))
        .filter(|&n| n > 0)
        .ok_or_else(|| "invalid number of regression terms".into())
}

// Each observation occupies one contiguous column in this transposed design.
fn design(spec: &Spec, p: usize, span: f64, start: f64, n: usize, x: &[Vec<f64>]) -> DMatrix<f64> {
    let mut result = DMatrix::zeros(p, n);
    for (i, mut col) in result.column_iter_mut().enumerate() {
        let t = (start + i as f64) / span;
        let (trend, known) = col.as_mut_slice().split_at_mut(p - x.len());
        if spec.kind == "SplineTrend" {
            spline(trend, t, spec);
        } else {
            polynomial(trend, t, spec.with_intercept);
        }
        for (value, series) in known.iter_mut().zip(x) {
            *value = series[i];
        }
    }
    result
}

pub(super) fn fit(spec: &Spec, y: &[f64], x: &[Vec<f64>], old: Option<&State>) -> Result<Fit> {
    let p = width(spec, x.len())?;
    let n = y.len();
    if old.is_none() && p > n {
        return Err(format!(
            "need at least {p} observations to fit the regression"
        ));
    }
    let start = spec.trend_offset as f64;
    let mut regression = match old {
        Some(state) => Regression::restore(state, p, x.len())?,
        None => Regression {
            span: (n - 1).max(1) as f64,
            next: 0.,
            factor: Vec::new(),
        },
    };
    regression.next = start + n as f64;
    let rows = design(spec, p, regression.span, start, n, x);
    let params = if let Some(s) = old {
        s.params.clone()
    } else {
        let svd = rows.transpose().svd(true, true);
        let tolerance = n as f64 * f64::EPSILON * svd.singular_values[0];
        if svd.singular_values.iter().any(|&v| v <= tolerance) {
            return Err("regression terms must be linearly independent".into());
        }
        let beta = svd.solve(&DVector::from_column_slice(y), tolerance)?;
        let mut factor = svd.v_t.ok_or("missing right singular vectors")?;
        for (mut row, &value) in factor.row_iter_mut().zip(svd.singular_values.iter()) {
            row /= value;
        }
        regression.factor = factor.as_slice().to_vec();
        beta.as_slice().to_vec()
    };
    let fitted = DVector::from_column_slice(&params).transpose() * rows;
    let state = State {
        selected: spec.kind.clone(),
        coefficients: params[p - x.len()..].to_vec(),
        params,
        payload: bincode::serialize(&regression).map_err(|e| e.to_string())?,
        ..Default::default()
    };
    Ok(Fit::new(y, state, fitted.as_slice().to_vec()))
}

pub(super) fn predict(spec: &Spec, s: &State, h: usize, x: &[Vec<f64>]) -> Result<Forecast> {
    let p = width(spec, x.len())?;
    let regression = Regression::restore(s, p, x.len())?;
    let rows = design(spec, p, regression.span, regression.next, h, x);
    let point = DVector::from_column_slice(&s.params).transpose() * &rows;
    let mut out = Forecast::new(point.as_slice().to_vec(), s.sigma);
    let factor = DMatrixView::from_slice(&regression.factor, p, p);
    let scaled = factor * rows;
    for (i, col) in scaled.column_iter().enumerate() {
        out.sd[i] *= (1. + col.norm_squared()).sqrt();
        out.covariates[i] = x.iter().zip(&s.coefficients).map(|(v, b)| v[i] * b).sum();
    }
    Ok(out)
}
