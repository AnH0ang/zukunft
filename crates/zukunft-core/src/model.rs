//! Resolve public names to the same numerical family for fit, prediction and simulation.
use crate::{
    arima, autoregressive, basic, bats, ces, ets, garch, mfles, mstl, tbats, theta, trend, Fit,
    Forecast, Result, Spec, State,
};

enum Family {
    Basic,
    Arima,
    AutoRegressive,
    Ces,
    Ets,
    Garch,
    Mfles,
    Mstl,
    Bats,
    Tbats,
    Theta,
    Trend,
}

impl Spec {
    fn family(&self) -> Family {
        match self.kind.as_str() {
            "ARIMA" | "AutoARIMA" => Family::Arima,
            "AutoRegressive" => Family::AutoRegressive,
            "AutoCES" => Family::Ces,
            "Holt" | "HoltWinters" | "AutoETS" => Family::Ets,
            "ARCH" | "GARCH" => Family::Garch,
            "MFLES" | "AutoMFLES" => Family::Mfles,
            "MSTL" => Family::Mstl,
            "BATS" => Family::Bats,
            "TBATS" | "AutoTBATS" => Family::Tbats,
            "Theta" | "AutoTheta" => Family::Theta,
            "PolynomialTrend" | "SplineTrend" => Family::Trend,
            _ => Family::Basic,
        }
    }

    /// Each contiguous block of h innovations belongs to a new trajectory.
    pub fn propagate(&self, state: &State, errors: &mut [f64]) -> Result<()> {
        let h = self.horizon;
        if h == 0 || !errors.len().is_multiple_of(h) {
            return Err("incomplete sample trajectories".into());
        }
        let paths = errors.chunks_mut(h);
        match self.family() {
            Family::Basic => basic::propagate(self, state, paths),
            Family::Arima => paths.for_each(|path| arima::propagate(path, state, self.period())),
            Family::AutoRegressive => {
                paths.for_each(|path| autoregressive::propagate(self, state, path))
            }
            Family::Ces => paths.for_each(|path| ces::propagate(self, state, path)),
            Family::Ets | Family::Mstl => ets::propagate(self, state, errors, h),
            Family::Garch => garch::simulate(self, state, errors),
            Family::Mfles | Family::Trend => (),
            Family::Bats => bats::simulate(state, errors, h)?,
            Family::Tbats => tbats::simulate(state, errors, h)?,
            Family::Theta => paths.for_each(|path| theta::propagate(state, path)),
        }
        Ok(())
    }
}

/// A fit or fixed-parameter update, followed by any number of forecasts.
pub trait Model {
    fn fit(&self, y: &[f64], x: &[Vec<f64>], previous: Option<&State>) -> Result<Fit>;
    fn predict(&self, state: &State, h: usize, x: &[Vec<f64>]) -> Result<Forecast>;
}

impl Model for Spec {
    fn fit(&self, y: &[f64], x: &[Vec<f64>], previous: Option<&State>) -> Result<Fit> {
        if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
            return Err(
                "target must contain finite values; impute missing history before fitting".into(),
            );
        }
        if x.iter()
            .any(|col| col.len() != y.len() || col.iter().any(|v| !v.is_finite()))
        {
            return Err("known regressors must be complete and finite".into());
        }
        match self.family() {
            Family::Basic => basic::fit(self, y, previous),
            Family::Arima => arima::fit(self, y, x, previous),
            Family::AutoRegressive => autoregressive::fit(self, y, x, previous),
            Family::Trend => trend::fit(self, y, x, previous),
            Family::Ces => ces::fit(self, y, previous),
            Family::Garch => garch::fit(self, y, previous),
            _ if !x.is_empty() => Err("this model does not accept known regressors".into()),
            Family::Ets => ets::fit(self, y, previous),
            Family::Mfles => mfles::fit(self, y, previous),
            Family::Mstl => mstl::fit(self, y, previous),
            Family::Bats => bats::fit(self, y, previous),
            Family::Tbats => tbats::fit(self, y, previous),
            Family::Theta => theta::fit(self, y, previous),
        }
    }

    fn predict(&self, state: &State, h: usize, x: &[Vec<f64>]) -> Result<Forecast> {
        if x.iter()
            .any(|col| col.len() != h || col.iter().any(|v| !v.is_finite()))
        {
            return Err("known regressors must be complete and finite over the horizon".into());
        }
        match self.family() {
            Family::Basic => basic::predict(self, state, h),
            Family::Arima => arima::predict(self, state, h, x),
            Family::AutoRegressive => Ok(autoregressive::predict(self, state, h, x)),
            Family::Ces => Ok(ces::predict(self, state, h)),
            Family::Ets => Ok(ets::predict(self, state, h)),
            Family::Garch => Ok(garch::predict(self, state, h)),
            Family::Mfles => mfles::predict(state, h),
            Family::Mstl => Ok(mstl::predict(self, state, h)),
            Family::Bats => bats::predict(self, state, h),
            Family::Tbats => tbats::predict(self, state, h),
            Family::Theta => Ok(theta::predict(state, h, &self.quantiles)),
            Family::Trend => trend::predict(self, state, h, x),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{arima, Spec, State};

    #[test]
    fn seasonal_accumulation_restarts_at_each_path_boundary() {
        let model = Spec {
            kind: "SeasonalNaive".into(),
            periods: vec![2],
            horizon: 4,
            ..Default::default()
        };
        let mut draws = [1., 2., 3., 4., 5., 6., 7., 8.];

        model.propagate(&State::default(), &mut draws).unwrap();

        let (first, second) = draws.split_at(model.horizon);
        assert_eq!(first, [1., 2., 4., 6.]);
        assert_eq!(second, [5., 6., 12., 14.]);
    }

    #[test]
    fn arma_impulse_decays_by_the_ar_coefficient_after_lag_one() {
        let state = State {
            params: vec![0.4, 0.2, 0.],
            levels: vec![1., 0., 1., 0., 0., 0.],
            ..Default::default()
        };
        let mut response = [1., 0., 0.];

        arima::propagate(&mut response, &state, 1);

        for (actual, expected) in response.into_iter().zip([1., 0.6, 0.24]) {
            assert!((actual - expected).abs() < 1e-14, "{actual} != {expected}");
        }
    }
}
