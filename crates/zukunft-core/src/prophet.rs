//! Gaussian segmented regression with a Laplace prior on changes of slope.
use crate::Result;
use nalgebra::{DMatrix, DVector};

type Matrix = DMatrix<f64>;
type Vector = DVector<f64>;

// Solve the penalized normal equations on the current active set. The first
// 'free' columns have Gaussian priors. Each remaining column is a hinge whose
// coefficient can be zero. At a sign crossing, walk up to the crossing, remove
// that hinge and solve again. New hinges enter by their residual correlation.
fn sparse_solve(gram: &Matrix, rhs: &Vector, free: usize, penalty: f64) -> Result<Vector> {
    let n = rhs.len();
    let mut active: Vec<usize> = (0..free).collect();
    let mut signs = Vector::zeros(n);
    let mut beta = Vector::zeros(n);
    for _ in 0..(10 * (n - free) + 10) {
        let size = active.len();
        let subset = Matrix::from_fn(size, size, |i, j| gram[(active[i], active[j])]);
        let target =
            Vector::from_iterator(size, active.iter().map(|&i| rhs[i] - penalty * signs[i]));
        let optimum = subset
            .cholesky()
            .ok_or("Singular trend design")?
            .solve(&target);
        let mut step = 1.;
        let mut drop = None;
        for (j, &i) in active.iter().enumerate().skip(free) {
            if optimum[j] * signs[i] < 0. {
                let fraction = beta[i] / (beta[i] - optimum[j]);
                if fraction < step {
                    step = fraction;
                    drop = Some(j);
                }
            }
        }
        for (j, &i) in active.iter().enumerate() {
            beta[i] += step * (optimum[j] - beta[i]);
        }
        if let Some(j) = drop {
            let i = active.swap_remove(j);
            beta[i] = 0.;
            signs[i] = 0.;
            continue;
        }
        let gradient = rhs - gram * &beta;
        let next = (free..n)
            .filter(|&i| signs[i] == 0.)
            .max_by(|&i, &j| gradient[i].abs().total_cmp(&gradient[j].abs()));
        match next {
            Some(i) if gradient[i].abs() > penalty + 1e-12 * rhs.amax().max(1.) => {
                signs[i] = gradient[i].signum();
                active.push(i);
            }
            _ => return Ok(beta),
        }
    }
    Err("Changepoint selection did not converge".into())
}

/// Solve a linearized Prophet step. The design has one column for each
/// trend, seasonal or exogenous coefficient followed by the candidate hinges.
/// Gaussian prior scales are supplied for all coefficients except the hinges.
pub fn fit(
    columns: &[Vec<f64>],
    y: &[f64],
    scales: &[f64],
    tau: f64,
    variance: f64,
) -> Result<Vec<f64>> {
    if y.len() < 2
        || scales.is_empty()
        || scales.len() > columns.len()
        || columns
            .iter()
            .any(|c| c.len() != y.len() || !c.iter().all(|v| v.is_finite()))
        || !y.iter().all(|v| v.is_finite())
        || scales
            .iter()
            .chain([&tau, &variance])
            .any(|&v| !v.is_finite() || v <= 0.)
    {
        return Err("Invalid segmented regression dimensions, observations or prior scales".into());
    }
    let x = Matrix::from_fn(y.len(), columns.len(), |i, j| columns[j][i]);
    let mut gram = x.tr_mul(&x);
    let rhs = x.tr_mul(&Vector::from_column_slice(y));
    // Keep aliased seasonal terms well conditioned on sparse calendars.
    for i in 0..columns.len() {
        let ridge = scales.get(i).map_or(0., |s| variance / (s * s));
        gram[(i, i)] += ridge.max(1e-13 * (1. + gram[(i, i)]));
    }
    Ok(sparse_solve(&gram, &rhs, scales.len(), variance / tau)?
        .as_slice()
        .to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_change_has_soft_threshold_solution() {
        let x = [vec![1., 1., 1., 1.], vec![0., 0., 1., 1.]];
        let y = [-1., -1., 1., 1.];
        let beta = fit(&x, &y, &[1e6], 1., 0.25).unwrap();
        assert!((beta[1] - 1.75).abs() < 1e-9);
        let flat = fit(&x, &y, &[1e6], 0.01, 0.25).unwrap();
        assert_eq!(flat[1], 0.);
        assert!(fit(&x, &y[..2], &[1.], 1., 1.).is_err());
    }
}
