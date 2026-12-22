//! Generated invariants at the single-series boundary, without Python or Polars.
use proptest::prelude::*;
use zukunft_core::{Model, Spec};

fn observations(min: usize, max: usize) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1000i16..=1000, min..=max)
        .prop_map(|y| y.into_iter().map(f64::from).collect())
}

proptest! {
    #[test]
    fn one_step_smoothing_never_uses_the_current_observation(
        y in observations(2, 99),
        weight in 0u16..=100,
        split in 1usize..99,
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
    }

    #[test]
    fn scaling_a_series_scales_its_seasonal_forecast(
        y in observations(24, 99 - 48),
        period in 1usize..=12,
        horizon in 1usize..=48,
        scale in -10i16..=10,
    ) {
        let model = Spec {
            kind: "SeasonalNaive".into(),
            periods: vec![period],
            ..Default::default()
        };
        let state = model.fit(&y, &[], None).unwrap().state;
        let result = model.predict(&state, horizon, &[]).unwrap();
        let k = f64::from(scale);
        let transformed: Vec<_> = y.iter().map(|v| k * v).collect();
        let scaled_state = model.fit(&transformed, &[], None).unwrap().state;
        let scaled = model.predict(&scaled_state, horizon, &[]).unwrap();

        for i in 0..horizon {
            prop_assert_eq!(scaled.point[i], k * result.point[i]);
            prop_assert!((scaled.sd[i] - k.abs() * result.sd[i]).abs() < 1e-9);
        }
    }
}
