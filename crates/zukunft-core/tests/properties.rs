//! Forecast identities over generated histories of at most 99 observations.
use proptest::prelude::*;
use zukunft_core::{Forecast, Model, Spec};

fn history(length: std::ops::RangeInclusive<usize>) -> impl Strategy<Value = Vec<f64>> {
    prop::collection::vec(-1000i16..=1000, length)
        .prop_map(|values| values.into_iter().map(f64::from).collect())
}

fn seasonal_forecast(y: &[f64], period: usize, horizon: usize) -> Forecast {
    let model = Spec {
        kind: "SeasonalNaive".into(),
        periods: vec![period],
        ..Spec::default()
    };
    let fit = model.fit(y, &[], None).unwrap();
    model.predict(&fit.state, horizon, &[]).unwrap()
}

proptest! {
    #[test]
    fn smoothing_at_the_cutoff_matches_a_forecast_from_the_prefix(
        y in history(2..=99),
        weight in 0u16..=100,
        split in 1usize..99,
    ) {
        let model = Spec {
            kind: "SimpleExponentialSmoothing".into(),
            alpha: Some(f64::from(weight) / 100.),
            ..Spec::default()
        };
        let cutoff = split.min(y.len() - 1);
        let prefix = model.fit(&y[..cutoff], &[], None).unwrap();
        let forecast = model.predict(&prefix.state, 1, &[]).unwrap();

        let update = model.fit(&y, &[], Some(&prefix.state)).unwrap();

        prop_assert_eq!(update.fitted[cutoff], forecast.point[0]);
    }

    #[test]
    fn seasonal_points_scale_with_sign_and_deviations_with_magnitude(
        y in history(24..=99 - 48),
        period in 1usize..=12,
        horizon in 1usize..=48,
        scale in -10i16..=10,
    ) {
        let factor = f64::from(scale);
        let scaled: Vec<_> = y.iter().map(|value| factor * value).collect();
        let baseline = seasonal_forecast(&y, period, horizon);

        let result = seasonal_forecast(&scaled, period, horizon);

        prop_assert_eq!(result.point.len(), horizon);
        prop_assert_eq!(result.sd.len(), horizon);
        for step in 0..horizon {
            prop_assert_eq!(result.point[step], factor * baseline.point[step], "step {}", step + 1);
            let expected = factor.abs() * baseline.sd[step];
            let actual = result.sd[step];
            prop_assert!((actual - expected).abs() < 1e-9,
                "step {} had deviation {}, expected {}", step + 1, actual, expected);
        }
    }
}
