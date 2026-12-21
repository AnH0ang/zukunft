//! Model invariants at the slice boundary, without Python or Polars.
use zukunft_core::{Model, Spec, State};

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
        window: if name.contains("Window") { 2 } else { 1 },
        lags: vec![1, 4],
        model: "ZZZ".into(),
        max_models: 8,
        max_rounds: 5,
        order: if name == "GARCH" {
            [1, 0, 1]
        } else {
            [1, 0, 0]
        },
        method: match name {
            "Theta" => "standard",
            "Croston" => "optimized",
            _ => "",
        }
        .into(),
        value: Some(5.),
        horizon: 5,
        ..Default::default()
    }
}

fn round_trip(m: &Spec) {
    let y = observations();
    let result = m
        .fit(&y[..56], &[], None)
        .unwrap_or_else(|e| panic!("{}: {e}", m.kind));
    let state = State::decode(&result.state.encode().unwrap()).unwrap();
    assert_eq!(state.n, 56);
    assert_eq!(result.fitted.len(), 56, "{}", m.kind);
    let initial = m.predict(&result.state, m.horizon, &[]).unwrap();
    let restored = m.predict(&state, m.horizon, &[]).unwrap();
    assert_eq!(restored.point, initial.point);
    assert_eq!(restored.point.len(), m.horizon);
    assert!(restored.point.iter().all(|v| v.is_finite()), "{}", m.kind);
    assert!(restored.sd.iter().all(|&v| v >= 0.));
    let mut innovations = [0.5, -0.5, 0., 0., 0.].repeat(2);
    m.propagate(&state, &mut innovations).unwrap();
    let (a, b) = innovations.split_at(5);
    assert!(a.iter().all(|v| v.is_finite()));
    assert_eq!(a, b, "a sample path must not alter the next path");
    let updated = m.fit(&y, &[], Some(&state)).unwrap();
    assert_eq!(updated.state.n, 60);
    assert_eq!(updated.fitted.len(), y.len());
    let future = m.predict(&updated.state, m.horizon, &[]).unwrap();
    assert!(future.point.iter().all(|v| v.is_finite()), "{}", m.kind);
}

#[test]
fn baseline_state_roundtrips() {
    for name in [
        "Constant",
        "Naive",
        "SeasonalNaive",
        "RandomWalkWithDrift",
        "HistoricAverage",
        "WindowAverage",
        "SeasonalWindowAverage",
        "SimpleExponentialSmoothing",
        "SeasonalExponentialSmoothing",
        "Croston",
        "ADIDA",
        "IMAPA",
        "TSB",
    ] {
        round_trip(&model(name));
    }
}

#[test]
fn optimized_state_roundtrips() {
    for name in [
        "Holt",
        "HoltWinters",
        "AutoETS",
        "AutoCES",
        "MSTL",
        "MFLES",
        "AutoMFLES",
        "TBATS",
        "AutoTBATS",
        "AutoRegressive",
        "AutoARIMA",
        "ARCH",
        "GARCH",
        "AutoTheta",
    ] {
        round_trip(&model(name));
    }
}

#[test]
fn exponential_and_theta_variants() {
    for method in ["standard", "dynamic", "optimized", "dynamic_optimized"] {
        for p in [1, 4] {
            round_trip(&Spec {
                method: method.into(),
                periods: vec![p],
                ..model("Theta")
            });
        }
    }
    for kind in ["Holt", "HoltWinters"] {
        round_trip(&Spec {
            alpha: Some(0.35),
            beta: Some(0.1),
            gamma: Some(0.1),
            phi: Some(0.95),
            ..model(kind)
        });
    }
    round_trip(&Spec {
        model: "ANN".into(),
        ..model("AutoETS")
    });
    for kind in ["MSTL", "AutoETS"] {
        round_trip(&Spec {
            periods: vec![1],
            ..model(kind)
        });
    }
}

#[test]
fn arima_filtered_and_integrated_states() {
    for order in [
        [0, 0, 0],
        [0, 1, 0],
        [0, 2, 0],
        [1, 0, 0],
        [0, 0, 1],
        [1, 1, 1],
        [2, 0, 0],
    ] {
        for method in ["ml", "css-ml"] {
            round_trip(&Spec {
                order,
                method: method.into(),
                ..model("ARIMA")
            });
        }
    }
    round_trip(&Spec {
        seasonal_order: [1, 0, 0],
        ..model("ARIMA")
    });
    let m = Spec {
        order: [0, 2, 0],
        ..model("ARIMA")
    };
    let fit = m.fit(&[1., 3., 5., 7., 9.], &[], None).unwrap();
    assert_eq!(
        m.predict(&fit.state, 3, &[]).unwrap().point,
        [11., 13., 15.]
    );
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
    let forecast = m.predict(&fit.state, m.horizon, &[]).unwrap();
    let mut path = vec![0.; m.horizon];
    path[0] = 1.;
    m.propagate(&fit.state, &mut path).unwrap();
    assert_eq!(path, [1., 1., 1., 1., 2., 2., 2., 2., 3.]);
    let mut sum = 0.;
    for (response, sd) in path.iter().zip(forecast.sd) {
        sum += response * response;
        assert!(((sd / fit.state.sigma).powi(2) - sum).abs() < 1e-10);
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
    let mut innovations = [0.; 3];
    m.propagate(&fit.state, &mut innovations).unwrap();
    assert_eq!(innovations, [0.; 3]);
}

#[test]
fn exogenous_effect_survives_updates() {
    let x = observations();
    let y: Vec<_> = x.iter().map(|v| 3. * v + 1.).collect();
    for kind in ["ARIMA", "AutoRegressive"] {
        let m = Spec {
            order: [0, 0, 0],
            ..model(kind)
        };
        let fitted = m.fit(&y[..55], &[x[..55].to_vec()], None).unwrap();
        let updated = m
            .fit(&y, std::slice::from_ref(&x), Some(&fitted.state))
            .unwrap();
        assert_eq!(updated.state.coefficients, fitted.state.coefficients);
        assert!((updated.state.coefficients[0] - 3.).abs() < 1e-8);
        let forecast = m.predict(&updated.state, 3, &[vec![1., 2., 3.]]).unwrap();
        for (effect, expected) in forecast.covariates.iter().zip([3., 6., 9.]) {
            assert!((*effect - expected).abs() < 1e-8);
        }
        for (actual, expected) in forecast.point.iter().zip([4., 7., 10.]) {
            assert!((*actual - expected).abs() < 1e-8);
        }
    }
    let m = Spec {
        order: [2, 0, 0],
        ..model("ARIMA")
    };
    let fit = m.fit(&y, std::slice::from_ref(&x), None).unwrap();
    assert!((fit.state.coefficients[0] - 3.).abs() < 1e-8);
    let forecast = m.predict(&fit.state, 2, &[vec![1., 2.]]).unwrap();
    assert!((forecast.covariates[1] - 6.).abs() < 1e-8);
}

#[test]
fn rejected_inputs_fail_before_simulation() {
    let m = model("Naive");
    assert!(m.fit(&[], &[], None).is_err());
    assert!(m.fit(&[f64::NAN], &[], None).is_err());
    assert!(m.fit(&[1., 2.], &[vec![2.]], None).is_err());
    let state = m.fit(&[1., 2.], &[], None).unwrap().state;
    assert!(m.predict(&state, 2, &[vec![1., f64::INFINITY]]).is_err());
    assert!(m.propagate(&state, &mut [1., 2.]).is_err());
    assert!(State::decode(&[]).is_err());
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
