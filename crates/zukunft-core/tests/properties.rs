//! Generated invariants at the single-series boundary, without Python or Polars.
use proptest::prelude::*;
use zukunft_core::numerics::{golden, normal_quantile};
use zukunft_core::{Model, Spec, State};

fn observations(min: usize) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1000i16..=1000, min..=128)
        .prop_map(|y| y.into_iter().map(f64::from).collect())
}

proptest! {
    #[test]
    fn scalar_search_finds_the_constrained_quadratic_minimum(
        center in -50f64..50.,
        curvature in 0.1f64..10.,
    ) {
        let estimate = golden(-30., 30., |x| curvature * (x - center).powi(2));
        prop_assert!((estimate - center.clamp(-30., 30.)).abs() < 1e-8);
    }

    #[test]
    fn one_step_smoothing_never_uses_the_current_observation(
        y in observations(2),
        weight in 0u16..=100,
        split in 1usize..128,
    ) {
        let alpha = f64::from(weight) / 100.;
        let model = Spec {
            kind: "SimpleExponentialSmoothing".into(),
            alpha: Some(alpha),
            ..Default::default()
        };
        let end = split.min(y.len() - 1);
        let prefix = model.fit(&y[..end], &[], None).unwrap();
        let next = model.predict(&prefix.state, 1, &[]).unwrap();
        let updated = model.fit(&y, &[], Some(&prefix.state)).unwrap();
        prop_assert_eq!(next.point[0], updated.fitted[end]);
        let mut level = y[0];
        for (&actual, &observed) in updated.fitted.iter().zip(&y).skip(1) {
            prop_assert!((actual - level).abs() < 1e-9);
            level += alpha * (observed - level);
        }
        prop_assert!((updated.state.levels[0] - level).abs() < 1e-9);
    }

    #[test]
    fn seasonal_windows_use_only_the_corresponding_lags(
        y in observations(48),
        period in 1usize..=12,
        window in 1usize..=4,
        horizon in 1usize..=36,
    ) {
        let model = Spec {
            kind: "SeasonalWindowAverage".into(),
            periods: vec![period],
            window,
            ..Default::default()
        };
        let fit = model.fit(&y, &[], None).unwrap();
        let result = model.predict(&fit.state, horizon, &[]).unwrap();
        let average = |t: usize| {
            (1..=window).map(|k| y[t - k * period]).sum::<f64>() / window as f64
        };
        for (t, &v) in fit.fitted.iter().enumerate() {
            if t < window * period {
                prop_assert!(v.is_nan());
            } else {
                prop_assert_eq!(v, average(t));
            }
        }
        for (step, &value) in result.point.iter().enumerate() {
            prop_assert_eq!(value, average(y.len() + step % period));
        }
    }

    #[test]
    fn seasonal_forecasts_round_trip_scale_and_preserve_interval_order(
        y in observations(24),
        period in 1usize..=12,
        horizon in 1usize..=48,
        scale in -10i16..=10,
        tail in 1u16..5000,
    ) {
        let model = Spec {
            kind: "SeasonalNaive".into(),
            periods: vec![period],
            ..Default::default()
        };
        let state = model.fit(&y, &[], None).unwrap().state;
        let restored = State::decode(&state.encode().unwrap()).unwrap();
        let result = model.predict(&state, horizon, &[]).unwrap();
        let replay = model.predict(&restored, horizon, &[]).unwrap();
        prop_assert_eq!(&result.point, &replay.point);
        prop_assert_eq!(&result.sd, &replay.sd);
        let k = f64::from(scale);
        let transformed: Vec<_> = y.iter().map(|v| k * v).collect();
        let scaled_state = model.fit(&transformed, &[], None).unwrap().state;
        let scaled = model.predict(&scaled_state, horizon, &[]).unwrap();
        let p = f64::from(tail) / 10_000.;
        let lo = normal_quantile(p);
        let hi = normal_quantile(1. - p);
        prop_assert!((lo + hi).abs() < 1e-10);
        prop_assert_eq!(result.point.len(), horizon);
        prop_assert_eq!(result.sd.len(), horizon);
        for (i, (&value, &sd)) in result.point.iter().zip(&result.sd).enumerate() {
            prop_assert_eq!(scaled.point[i], k * value);
            prop_assert!((scaled.sd[i] - k.abs() * sd).abs() < 1e-9);
            prop_assert!(value + lo * sd <= value && value <= value + hi * sd);
        }
    }

    #[test]
    fn differencing_each_seasonal_path_recovers_its_own_innovations(
        shocks in observations(2),
        period in 1usize..=12,
    ) {
        let h = shocks.len() / 2;
        let model = Spec {
            kind: "SeasonalNaive".into(),
            periods: vec![period],
            horizon: h,
            ..Default::default()
        };
        let state = model.fit(&vec![0.; period], &[], None).unwrap().state;
        let mut paths = shocks[..2 * h].to_vec();
        model.propagate(&state, &mut paths).unwrap();
        for (path, original) in paths.chunks_exact(h).zip(shocks.chunks_exact(h)) {
            for (i, &v) in path.iter().enumerate() {
                let lag = if i < period { 0. } else { path[i - period] };
                prop_assert_eq!(v - lag, original[i]);
            }
        }
    }
}
