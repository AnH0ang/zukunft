//! Innovations form of the Gaussian likelihood. The first column of the
//! stationary covariance solves a small linear system. The companion shift
//! recovers the other columns without a Kronecker product.
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub(super) struct Filter {
    ar: Vec<f64>,
    load: Vec<f64>,
    state: Vec<f64>,
    covariance: Vec<f64>,
    delta: Vec<f64>,
    history: Vec<f64>,
}

fn stationary_covariance(a: &[f64], b: &[f64]) -> Option<Vec<f64>> {
    let r = a.len();
    let mut system = DMatrix::<f64>::identity(r, r);
    let mut rhs = DVector::<f64>::zeros(r);
    for i in 0..r {
        for j in 0..r - i {
            system[(i, 0)] -= a[i + j] * a[j];
            if j + 1 < r {
                system[(i, j + 1)] -= a[i + j];
            }
            if i + j + 1 < r {
                system[(i, i + j + 1)] -= a[j];
            }
            rhs[i] += b[i + j] * b[j];
        }
    }
    let mut first = system.lu().solve(&rhs)?.as_slice().to_vec();
    if first[0] < 0. || !first[0].is_finite() {
        return None;
    }
    first.push(0.);
    let mut v = vec![0.; r * r];
    for i in (0..r).rev() {
        for j in i..r {
            let value = b[i] * b[j]
                + a[i] * a[j] * first[0]
                + a[i] * first[j + 1]
                + a[j] * first[i + 1]
                + if j + 1 < r {
                    v[(i + 1) * r + j + 1]
                } else {
                    0.
                };
            v[i * r + j] = value;
            v[j * r + i] = value;
        }
    }
    Some(v)
}

impl Filter {
    pub fn new(mut ar: Vec<f64>, mut ma: Vec<f64>) -> Option<Self> {
        let r = ar.len().max(ma.len() + 1);
        ar.resize(r, 0.);
        ma.insert(0, 1.);
        ma.resize(r, 0.);
        let covariance = stationary_covariance(&ar, &ma)?;
        Some(Self {
            ar,
            load: ma,
            state: vec![0.; r],
            covariance,
            delta: Vec::new(),
            history: Vec::new(),
        })
    }

    /// Integrate over unobserved values before the start of the series. In
    /// the first d steps each incoming observation identifies one more lag.
    /// After that only the stationary block is needed for filtering.
    pub fn initialize(
        &mut self,
        values: &[f64],
        delta: &[f64],
        errors: &mut Vec<f64>,
    ) -> Option<()> {
        if delta.is_empty() {
            return Some(());
        }
        let r = self.state.len();
        let size = r + delta.len();
        let mut x = vec![0.; size];
        let mut cov = vec![0.; size * size];
        for i in 0..r {
            cov[i * size..i * size + r].copy_from_slice(&self.covariance[i * r..i * r + r]);
        }
        for i in r..size {
            cov[i * size + i] = 1e6;
        }
        let mut gain = vec![0.; size];
        let mut next = vec![0.; size * size];
        for i in 0..delta.len() {
            let level = values[i]
                - values[..i]
                    .iter()
                    .rev()
                    .zip(delta)
                    .map(|(v, d)| v * d)
                    .sum::<f64>();
            let observation = |a: &[f64]| {
                a[0] + a[r..]
                    .iter()
                    .zip(&delta[i..])
                    .map(|(v, d)| v * d)
                    .sum::<f64>()
            };
            let residual = level - observation(&x);
            for (g, row) in gain.iter_mut().zip(cov.chunks_exact(size)) {
                *g = observation(row);
            }
            let variance = observation(&gain);
            if variance <= 0. {
                return None;
            }
            errors.push(residual / variance.sqrt());
            for j in 0..size {
                x[j] += gain[j] * residual / variance;
                for k in 0..size {
                    cov[j * size + k] -= gain[j] * gain[k] / variance;
                }
            }
            let first = x[0];
            for j in 0..r {
                x[j] = self.ar[j] * first + if j + 1 < r { x[j + 1] } else { 0. };
                for k in 0..size {
                    next[j * size + k] = self.ar[j] * cov[k]
                        + if j + 1 < r {
                            cov[(j + 1) * size + k]
                        } else {
                            0.
                        };
                }
            }
            for j in 0..r {
                for k in 0..r {
                    cov[j * size + k] = self.load[j] * self.load[k]
                        + self.ar[k] * next[j * size]
                        + if k + 1 < r {
                            next[j * size + k + 1]
                        } else {
                            0.
                        };
                }
                for k in r..size {
                    cov[j * size + k] = next[j * size + k];
                    cov[k * size + j] = next[j * size + k];
                }
            }
        }
        self.state.copy_from_slice(&x[..r]);
        for i in 0..r {
            self.covariance[i * r..i * r + r].copy_from_slice(&cov[i * size..i * size + r]);
        }
        Some(())
    }

    pub fn likelihood(
        &mut self,
        values: &[f64],
        mut errors: Option<&mut Vec<f64>>,
    ) -> Option<(f64, f64)> {
        let r = self.state.len();
        let mut gain = vec![0.; r];
        let (mut ss, mut logdet) = (0., 0.);
        for &value in values {
            let scale = self.covariance[0];
            if scale <= 0. || !scale.is_finite() {
                return None;
            }
            let e = value - self.state[0];
            ss += e * e / scale;
            logdet += scale.ln();
            if let Some(res) = &mut errors {
                res.push(e / scale.sqrt());
            }
            // Conditioning on the observed first component eliminates its
            // covariance row. The next covariance is a shift plus rank one.
            gain[1..].copy_from_slice(&self.covariance[1..r]);
            for i in 0..r {
                self.state[i] = self.ar[i] * value
                    + if i + 1 < r {
                        self.state[i + 1] + gain[i + 1] * e / scale
                    } else {
                        0.
                    };
                for j in i..r {
                    self.covariance[i * r + j] = self.load[i] * self.load[j]
                        + if j + 1 < r {
                            self.covariance[(i + 1) * r + j + 1] - gain[i + 1] * gain[j + 1] / scale
                        } else {
                            0.
                        };
                }
            }
        }
        let n = values.len() as f64;
        Some((
            0.5 * ((ss / n).max(f64::MIN_POSITIVE).ln() + logdet / n),
            ss,
        ))
    }

    pub fn anchors(&mut self, delta: Vec<f64>, values: &[f64]) {
        self.history = values.iter().rev().take(delta.len()).copied().collect();
        self.delta = delta;
        let r = self.state.len();
        for i in 0..r {
            for j in 0..i {
                self.covariance[i * r + j] = self.covariance[j * r + i];
            }
        }
    }

    pub fn forecast(&self, point: &mut [f64], sd: &mut [f64]) {
        let r = self.state.len();
        let size = r + self.history.len();
        let mut x = DVector::zeros(size);
        x.rows_mut(0, r).copy_from_slice(&self.state);
        x.rows_mut(r, size - r).copy_from_slice(&self.history);
        let mut v = DVector::zeros(size);
        v[0] = 1.;
        v.rows_mut(r, size - r).copy_from_slice(&self.delta);
        let mut a = DMatrix::zeros(size, size);
        let mut b = DVector::zeros(size);
        for i in 0..r {
            a[(i, 0)] = self.ar[i];
            b[i] = self.load[i];
            if i + 1 < r {
                a[(i, i + 1)] = 1.;
            }
        }
        if size > r {
            a.row_mut(r).copy_from(&v.transpose());
            for i in r + 1..size {
                a[(i, i - 1)] = 1.;
            }
        }
        let mut cov = DMatrix::zeros(size, size);
        cov.view_mut((0, 0), (r, r))
            .copy_from(&DMatrix::from_row_slice(r, r, &self.covariance));
        // Accumulate the future shock response in reverse time. This also
        // includes uncertainty in the last filtered state.
        let mut z = v;
        let mut accumulated = 0.;
        for (estimate, scale) in point.iter_mut().zip(sd) {
            *estimate = z.dot(&x);
            *scale *= (z.dot(&(&cov * &z)) + accumulated).max(0.).sqrt();
            accumulated += z.dot(&b).powi(2);
            z = a.tr_mul(&z);
        }
    }
}
