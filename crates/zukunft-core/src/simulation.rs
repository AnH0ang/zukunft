//! Propagate innovations through each fitted recursion before inverse transforms.
use crate::{ces, Result, Spec, State};
fn integrate(path: &mut [f64], lag: usize) {
    for i in lag..path.len() {
        path[i] += path[i - lag];
    }
}

fn arima(path: &mut [f64], s: &State, period: usize) {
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
        integrate(path, 1);
    }
    for _ in 0..sd {
        integrate(path, period);
    }
}

impl Spec {
    /// Each contiguous block of h innovations belongs to a new trajectory.
    pub fn propagate(&self, s: &State, errors: &mut [f64]) -> Result<()> {
        let h = self.horizon;
        if h == 0 || !errors.len().is_multiple_of(h) {
            return Err("incomplete sample trajectories".into());
        }
        match self.kind.as_str() {
            "Holt" | "HoltWinters" | "AutoETS" | "MSTL" => {
                crate::ets::propagate(self, s, errors, h);
                return Ok(());
            }
            "TBATS" | "AutoTBATS" => return crate::tbats::simulate(s, errors, h),
            "GARCH" | "ARCH" => {
                crate::garch::simulate(self, s, errors);
                return Ok(());
            }
            _ => (),
        }
        for path in errors.chunks_mut(h) {
            match self.kind.as_str() {
                "Naive" | "RandomWalkWithDrift" => integrate(path, 1),
                "SeasonalNaive" => integrate(path, self.period()),
                "SimpleExponentialSmoothing" | "SeasonalExponentialSmoothing" => {
                    let mut delta = vec![0.; s.params.len()];
                    for (i, e) in path.iter_mut().enumerate() {
                        let j = i % s.params.len();
                        let residual = *e;
                        *e += delta[j];
                        delta[j] += s.params[j] * residual;
                    }
                }
                "AutoRegressive" => {
                    for i in 0..h {
                        for (&lag, &coef) in self.lags.iter().zip(&s.params[1..]) {
                            if lag <= i {
                                path[i] += coef * path[i - lag];
                            }
                        }
                    }
                }
                "AutoARIMA" | "ARIMA" => arima(path, s, self.period()),
                "AutoCES" => {
                    let mut impulse = vec![0.; s.levels.len()];
                    for (i, e) in path.iter_mut().enumerate() {
                        let mut copy = impulse.clone();
                        let predicted = ces::step(
                            &mut copy,
                            self.period(),
                            s.n + i,
                            &s.selected,
                            &s.params,
                            None,
                        )
                        .0;
                        *e += predicted;
                        ces::step(
                            &mut impulse,
                            self.period(),
                            s.n + i,
                            &s.selected,
                            &s.params,
                            Some(*e),
                        );
                    }
                }
                "Theta" | "AutoTheta" => crate::theta::propagate(s, path),
                _ => (),
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn seasonal_paths_do_not_share_state() {
        let spec = Spec {
            kind: "SeasonalNaive".into(),
            periods: vec![2],
            horizon: 4,
            ..Default::default()
        };
        let mut e = [1., 2., 3., 4., 5., 6., 7., 8.];
        spec.propagate(&State::default(), &mut e).unwrap();
        assert_eq!(e, [1., 2., 4., 6., 5., 6., 12., 14.]);
    }

    #[test]
    fn arma_pulse() {
        let state = State {
            params: vec![0.4, 0.2, 0.],
            levels: vec![1., 0., 1., 0., 0., 0.],
            ..Default::default()
        };
        let mut e = [1., 0., 0.];
        arima(&mut e, &state, 1);
        assert!((e[1] - 0.6).abs() < 1e-14);
        assert!((e[2] - 0.24).abs() < 1e-14);
    }
}
