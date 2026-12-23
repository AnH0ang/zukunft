//! Linear Gaussian filtering and forecasting. Matrices use row-major storage.
use crate::Result;

/// Time-invariant matrices and optional time-varying intercepts. The state
/// intercept is added before observing each row, including the first one.
pub struct System {
    pub transition: Vec<f64>,
    pub design: Vec<f64>,
    pub state_cov: Vec<f64>,
    pub obs_cov: Vec<f64>,
    pub state_intercept: Vec<f64>,
    pub obs_intercept: Vec<f64>,
}

/// Prior for the next observation before adding its state intercept.
pub struct Prior {
    pub mean: Vec<f64>,
    pub covariance: Vec<f64>,
}

pub struct Output {
    pub loss: f64,
    pub fitted: Vec<f64>,
    pub variance: Vec<f64>,
    pub next: Prior,
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

// Seasonal and autoregressive states mostly shift values by one position.
// Keep the nonzero columns of each row so covariance propagation takes
// quadratic time for a companion matrix, even for long seasonal periods.
struct Row(Vec<(usize, f64)>);

impl Row {
    fn matrix(entries: &[f64], width: usize) -> Vec<Self> {
        entries
            .chunks_exact(width)
            .map(|row| {
                Self(
                    row.iter()
                        .copied()
                        .enumerate()
                        .filter(|(_, x)| *x != 0.)
                        .collect(),
                )
            })
            .collect()
    }

    fn apply(&self, x: &[f64]) -> f64 {
        self.0.iter().map(|&(i, a)| a * x[i]).sum()
    }
}

// Compute cross = A P, then out = cross A' + noise. The input and output
// covariances can be the same buffer after the first product is complete.
fn product(rows: &[Row], p: &[f64], width: usize, cross: &mut [f64]) {
    cross.fill(0.);
    for (row, result) in rows.iter().zip(cross.chunks_exact_mut(width)) {
        for &(j, weight) in &row.0 {
            for (dest, value) in result.iter_mut().zip(&p[j * width..(j + 1) * width]) {
                *dest += weight * value;
            }
        }
    }
}

fn covariance(cross: &[f64], rows: &[Row], noise: &[f64], width: usize, out: &mut [f64]) {
    let n = rows.len();
    for (i, row) in cross.chunks_exact(width).enumerate() {
        for (j, col) in rows[..=i].iter().enumerate() {
            let v = noise[i * n + j] + col.apply(row);
            out[i * n + j] = v;
            out[j * n + i] = v;
        }
    }
}

// Factor the innovation covariance as L L'. Whiten the residual and
// cross-covariance together so neither an inverse nor a gain matrix is needed.
fn condition(
    prior: &mut Prior,
    innovation: &mut [f64],
    cross: &mut [f64],
    residual: &mut [f64],
) -> Result<f64> {
    let k = residual.len();
    let d = prior.mean.len();
    let mut loss = 0.;
    for i in 0..k {
        let (done, rest) = innovation.split_at_mut(i * k);
        let row = &mut rest[..k];
        let (previous, remaining) = cross.split_at_mut(i * d);
        let update = &mut remaining[..d];
        for j in 0..i {
            let factor = (row[j] - dot(&row[..j], &done[j * k..j * k + j])) / done[j * k + j];
            row[j] = factor;
            residual[i] -= factor * residual[j];
            for (u, v) in update.iter_mut().zip(&previous[j * d..(j + 1) * d]) {
                *u -= factor * v;
            }
        }
        let variance = row[i] - dot(&row[..i], &row[..i]);
        if !variance.is_finite() || variance <= 0. {
            return Err("innovation covariance must be positive definite".into());
        }
        let scale = variance.sqrt();
        row[i] = scale;
        residual[i] /= scale;
        loss += variance.ln() + residual[i].powi(2);
        for (a, u) in prior.mean.iter_mut().zip(update.iter_mut()) {
            *u /= scale;
            *a += residual[i] * *u;
        }
        for (a, &u) in prior.covariance.chunks_exact_mut(d).zip(update.iter()) {
            for (cell, &v) in a.iter_mut().zip(update.iter()) {
                *cell -= u * v;
            }
        }
    }
    Ok(0.5 * (loss + (k as f64) * std::f64::consts::TAU.ln()))
}

impl System {
    /// With observations, compute Gaussian innovations and their negative
    /// log likelihood. Without them, propagate the prior through the horizon.
    pub fn run(
        &self,
        mut prior: Prior,
        observations: Option<&[f64]>,
        steps: usize,
        burn: usize,
        store: bool,
    ) -> Result<Output> {
        let d = prior.mean.len();
        let k = self.design.len().checked_div(d).unwrap_or_default();
        if d == 0
            || k == 0
            || self.design.len() != d * k
            || self.transition.len() != d * d
            || self.state_cov.len() != d * d
            || prior.covariance.len() != d * d
            || self.obs_cov.len() != k * k
            || steps == 0
            || burn >= steps
            || steps.checked_mul(k).is_none()
            || steps.checked_mul(d).is_none()
            || observations.is_some_and(|v| v.len() != steps * k)
            || (!self.state_intercept.is_empty() && self.state_intercept.len() != steps * d)
            || (!self.obs_intercept.is_empty() && self.obs_intercept.len() != steps * k)
        {
            return Err("invalid Kalman system dimensions or insufficient observations".into());
        }
        let mut loss = 0.;
        let design = Row::matrix(&self.design, d);
        let transition = Row::matrix(&self.transition, d);
        let capacity = if store { steps * k } else { 0 };
        let mut fitted = Vec::with_capacity(capacity);
        let mut variance = Vec::with_capacity(capacity);
        let mut cross = vec![0.; k * d];
        let mut innovation = vec![0.; k * k];
        let mut residual = vec![0.; k];
        let mut temp = vec![0.; d * d];
        let mut next = vec![0.; d];
        for t in 0..steps {
            if !self.state_intercept.is_empty() {
                for (v, add) in prior.mean.iter_mut().zip(&self.state_intercept[t * d..]) {
                    *v += add;
                }
            }
            product(&design, &prior.covariance, d, &mut cross);
            covariance(&cross, &design, &self.obs_cov, d, &mut innovation);
            for (i, row) in design.iter().enumerate() {
                let idx = t * k + i;
                let mean = row.apply(&prior.mean)
                    + self.obs_intercept.get(idx).copied().unwrap_or_default();
                if let Some(y) = observations {
                    residual[i] = y[idx] - mean;
                }
                if store {
                    fitted.push(mean);
                    variance.push(innovation[i * k + i]);
                }
            }
            if observations.is_some() {
                let contribution =
                    condition(&mut prior, &mut innovation, &mut cross, &mut residual)?;
                if t >= burn {
                    loss += contribution;
                }
            }
            for (v, row) in next.iter_mut().zip(&transition) {
                *v = row.apply(&prior.mean);
            }
            std::mem::swap(&mut prior.mean, &mut next);
            product(&transition, &prior.covariance, d, &mut temp);
            covariance(
                &temp,
                &transition,
                &self.state_cov,
                d,
                &mut prior.covariance,
            );
        }
        if !loss.is_finite()
            || !prior
                .mean
                .iter()
                .chain(&prior.covariance)
                .all(|x| x.is_finite())
        {
            return Err("non-finite Kalman filter result".into());
        }
        Ok(Output {
            loss,
            fitted,
            variance,
            next: prior,
        })
    }
}
