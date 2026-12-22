//! Model invariants at the slice boundary, without Python or Polars.
use zukunft_core::{Model, Spec};

fn observations() -> Vec<f64> {
    (0..60)
        .map(|i| {
            let time = i as f64;
            25. + 0.1 * time + [0.2, 1.1, -0.5, 0.7][i % 4] + (0.25 * time * time).sin() * 0.2
        })
        .collect()
}

fn model(name: &str) -> Spec {
    Spec {
        kind: name.into(),
        periods: vec![4],
        lags: vec![1, 4],
        model: "ZZZ".into(),
        max_models: 8,
        order: if name == "GARCH" {
            [1, 0, 1]
        } else {
            [1, 0, 0]
        },
        horizon: 5,
        ..Default::default()
    }
}

#[test]
fn each_sample_path_starts_from_the_same_state() {
    for name in [
        "SeasonalExponentialSmoothing",
        "HoltWinters",
        "ARIMA",
        "GARCH",
        "TBATS",
    ] {
        let m = model(name);
        let state = m.fit(&observations(), &[], None).unwrap().state;
        let mut paths = [0.5, -0.5, 0., 0., 0.].repeat(2);

        m.propagate(&state, &mut paths).unwrap();

        let (first, second) = paths.split_at(m.horizon);
        assert_eq!(first, second, "{name}");
    }
}

#[test]
fn updating_with_more_history_preserves_the_selected_model() {
    let y = observations();
    for name in [
        "AutoETS",
        "AutoCES",
        "TBATS",
        "AutoARIMA",
        "GARCH",
        "AutoTheta",
    ] {
        let m = model(name);
        let prior = m.fit(&y[..56], &[], None).unwrap();

        let updated = m.fit(&y, &[], Some(&prior.state)).unwrap();

        assert_eq!(updated.state.selected, prior.state.selected, "{name}");
        assert_eq!(updated.fitted.len(), y.len(), "{name}");
    }
}

#[test]
fn second_differences_continue_a_linear_trend() {
    let m = Spec {
        order: [0, 2, 0],
        ..model("ARIMA")
    };
    let fit = m.fit(&[1., 3., 5., 7., 9.], &[], None).unwrap();

    let result = m.predict(&fit.state, 3, &[]).unwrap();

    assert_eq!(result.point, [11., 13., 15.]);
}

#[test]
fn seasonal_and_ordinary_integration_agree_with_impulse_variance() {
    let m = Spec {
        order: [0, 1, 0],
        seasonal_order: [0, 1, 0],
        horizon: 9,
        ..model("ARIMA")
    };
    let fit = m.fit(&observations(), &[], None).unwrap();
    let mut path = vec![0.; m.horizon];
    path[0] = 1.;

    m.propagate(&fit.state, &mut path).unwrap();
    let forecast = m.predict(&fit.state, m.horizon, &[]).unwrap();

    assert_eq!(path, [1., 1., 1., 1., 2., 2., 2., 2., 3.]);
    // Forecast variance accumulates the squared impulse responses.
    let variance = [1., 2., 3., 4., 8., 12., 16., 20., 29.];
    for (i, expected) in variance.iter().enumerate() {
        assert!(((forecast.sd[i] / fit.state.sigma).powi(2) - expected).abs() < 1e-10);
    }
}

#[test]
fn fixed_holt_initial_state_is_replayed_without_refitting() {
    let m = Spec {
        initial_level: Some(1.),
        initial_trend: Some(0.5),
        alpha: Some(0.3),
        beta: Some(0.1),
        phi: Some(1.),
        ..model("Holt")
    };
    let y = [1.5, 2., 2.5, 3., 3.5];
    let fit = m.fit(&y[..3], &[], None).unwrap();
    let updated = m.fit(&y, &[], Some(&fit.state)).unwrap();
    assert_eq!(updated.state.params, fit.state.params);
    assert_eq!(updated.fitted, y);
    assert_eq!(updated.state.sigma, 0.);
    assert_eq!(
        m.predict(&updated.state, 3, &[]).unwrap().point,
        [4., 4.5, 5.]
    );
}

#[test]
fn explicitly_damped_holt_uses_a_geometric_trend() {
    let m = Spec {
        initial_level: Some(0.),
        initial_trend: Some(8.),
        alpha: Some(0.3),
        beta: Some(0.1),
        phi: Some(0.5),
        horizon: 3,
        ..model("Holt")
    };
    let fit = m.fit(&[4., 6., 7.], &[], None).unwrap();
    let future = m.predict(&fit.state, m.horizon, &[]).unwrap();
    assert_eq!(future.point, [7.5, 7.75, 7.875]);
}

#[test]
fn exogenous_effect_survives_updates() {
    let x = observations();
    let y: Vec<_> = x.iter().map(|v| 3. * v + 1.).collect();
    for (kind, order) in [
        ("ARIMA", [0, 0, 0]),
        ("ARIMA", [2, 0, 0]),
        ("AutoRegressive", [0, 0, 0]),
    ] {
        let m = Spec {
            order,
            ..model(kind)
        };
        let fitted = m.fit(&y[..55], &[x[..55].to_vec()], None).unwrap();
        let updated = m
            .fit(&y, std::slice::from_ref(&x), Some(&fitted.state))
            .unwrap();
        let forecast = m.predict(&updated.state, 3, &[vec![1., 2., 3.]]).unwrap();

        assert_eq!(updated.state.coefficients, fitted.state.coefficients);
        for (i, effect) in [3., 6., 9.].iter().enumerate() {
            assert!((forecast.covariates[i] - effect).abs() < 1e-8);
            assert!((forecast.point[i] - (effect + 1.)).abs() < 1e-8);
        }
    }
}

#[test]
fn fit_rejects_empty_nonfinite_and_misaligned_inputs() {
    let m = model("Naive");
    assert!(m.fit(&[], &[], None).is_err());
    assert!(m.fit(&[f64::NAN], &[], None).is_err());
    assert!(m.fit(&[1., 2.], &[vec![2.]], None).is_err());
}

#[test]
fn forecast_rejects_nonfinite_regressors_and_incomplete_paths() {
    let m = model("Naive");
    let state = m.fit(&[1., 2.], &[], None).unwrap().state;

    assert!(m.predict(&state, 2, &[vec![1., f64::INFINITY]]).is_err());
    assert!(m.propagate(&state, &mut [1., 2.]).is_err());
}

#[test]
fn invalid_models_and_histories_fail_to_fit() {
    for name in [
        "SeasonalNaive",
        "AutoRegressive",
        "RandomWalkWithDrift",
        "ARIMA",
        "unknown",
    ] {
        assert!(model(name).fit(&[1.], &[], None).is_err(), "{name}");
    }
    assert!(model("Croston").fit(&[-1., 2.], &[], None).is_err());
}
