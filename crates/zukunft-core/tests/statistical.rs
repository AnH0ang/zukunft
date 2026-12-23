//! Forecasts, fixed-parameter updates and impulse responses of single-series models.
use zukunft_core::{Model, Result, Spec, State};

fn quarterly_sales() -> [f64; 60] {
    let offsets = [0.2, 1.1, -0.5, 0.7];
    std::array::from_fn(|i| {
        let t = i as f64;
        25. + 0.1 * t + offsets[i % 4] + 0.2 * (0.25 * t * t).sin()
    })
}

fn quarterly_model(kind: &str) -> Spec {
    Spec {
        kind: kind.into(),
        periods: vec![4],
        lags: vec![1, 4],
        model: match kind {
            "AutoCES" => "Z",
            "AutoETS" => "ZZZ",
            _ => "",
        }
        .into(),
        max_models: 8,
        order: if kind == "GARCH" {
            [1, 0, 1]
        } else {
            [1, 0, 0]
        },
        horizon: 5,
        ..Spec::default()
    }
}

#[track_caller]
fn assert_values(actual: &[f64], expected: &[f64], tolerance: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (value, target)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (value - target).abs() < tolerance,
            "{label} at step {} returned {value}, expected {target}",
            i + 1
        );
    }
}

#[test]
fn identical_innovations_produce_identical_paths() {
    let y = quarterly_sales();
    let innovations = [0.5, -0.5, 0., 0., 0.];

    for kind in [
        "SeasonalExponentialSmoothing",
        "HoltWinters",
        "ARIMA",
        "GARCH",
        "TBATS",
    ] {
        let model = quarterly_model(kind);
        let fit = model.fit(&y, &[], None).expect(kind);
        let mut paths = innovations.repeat(2);

        model.propagate(&fit.state, &mut paths).expect(kind);

        let (first, second) = paths.split_at(innovations.len());
        assert_eq!(first, second, "{kind}");
    }
}

#[test]
fn updating_with_an_extra_year_retains_the_selected_model() {
    let y = quarterly_sales();
    let history = &y[..y.len() - 4];

    for kind in [
        "AutoETS",
        "AutoCES",
        "TBATS",
        "AutoARIMA",
        "GARCH",
        "AutoTheta",
    ] {
        let model = quarterly_model(kind);
        let initial = model.fit(history, &[], None).expect(kind);

        let updated = model.fit(&y, &[], Some(&initial.state)).expect(kind);

        assert_eq!(updated.state.selected, initial.state.selected, "{kind}");
        assert_eq!(updated.fitted.len(), y.len(), "{kind}");
    }
}

#[test]
fn twice_integrated_arima_continues_a_line() -> Result<()> {
    let model = Spec {
        order: [0, 2, 0],
        ..quarterly_model("ARIMA")
    };
    let history = [1., 3., 5., 7., 9.];
    let fit = model.fit(&history, &[], None)?;

    let forecast = model.predict(&fit.state, 3, &[])?;

    assert_eq!(forecast.point, [11., 13., 15.]);
    Ok(())
}

#[test]
fn seasonal_mean_variance_accounts_for_uneven_phase_counts() -> Result<()> {
    let model = Spec {
        kind: "SeasonalAverage".into(),
        periods: vec![2],
        ..Spec::default()
    };
    let fit = model.fit(&[1., 10., 3., 14., 8.], &[], None)?;
    let forecast = model.predict(&fit.state, 2, &[])?;

    assert_eq!(forecast.point, [12., 4.]);
    // Pooled SSE is 34 on three residual degrees of freedom. The
    // two phase means contribute 1/2 and 1/3 of the pooled variance.
    let expected = [17f64.sqrt(), 136f64.sqrt() / 3.];
    assert_values(&forecast.sd, &expected, 1e-12, "seasonal mean");
    Ok(())
}

fn seasonal_random_walk() -> (Spec, State) {
    let model = Spec {
        order: [0, 1, 0],
        seasonal_order: [0, 1, 0],
        horizon: 9,
        ..quarterly_model("ARIMA")
    };
    let fit = model.fit(&quarterly_sales(), &[], None).unwrap();
    (model, fit.state)
}

#[test]
fn seasonal_integration_adds_one_impulse_per_year() -> Result<()> {
    let (model, state) = seasonal_random_walk();
    let mut impulse = vec![0.; model.horizon];
    impulse[0] = 1.;

    model.propagate(&state, &mut impulse)?;

    assert_eq!(impulse, [1., 1., 1., 1., 2., 2., 2., 2., 3.]);
    Ok(())
}

#[test]
fn forecast_variance_accumulates_squared_impulse_responses() -> Result<()> {
    let (model, state) = seasonal_random_walk();

    let forecast = model.predict(&state, model.horizon, &[])?;

    let variances: Vec<_> = forecast
        .sd
        .iter()
        .map(|sd| (sd / state.sigma).powi(2))
        .collect();
    let expected = [1., 2., 3., 4., 8., 12., 16., 20., 29.];
    assert_values(&variances, &expected, 1e-10, "variance");
    Ok(())
}

fn holt(level: f64, trend: f64, damping: f64) -> Spec {
    Spec {
        initial_level: Some(level),
        initial_trend: Some(trend),
        alpha: Some(0.3),
        beta: Some(0.1),
        phi: Some(damping),
        horizon: 3,
        ..quarterly_model("Holt")
    }
}

#[test]
fn holt_replays_a_fixed_trend_without_refitting() -> Result<()> {
    let model = holt(1., 0.5, 1.);
    let y = [1.5, 2., 2.5, 3., 3.5];
    let initial = model.fit(&y[..3], &[], None)?;

    let updated = model.fit(&y, &[], Some(&initial.state))?;
    let forecast = model.predict(&updated.state, model.horizon, &[])?;

    assert_eq!(updated.state.params, initial.state.params);
    assert_eq!(updated.fitted, y);
    assert_eq!(updated.state.sigma, 0.);
    assert_eq!(forecast.point, [4., 4.5, 5.]);
    Ok(())
}

#[test]
fn damped_holt_halves_each_increment() -> Result<()> {
    let model = holt(0., 8., 0.5);
    let fit = model.fit(&[4., 6., 7.], &[], None)?;

    let forecast = model.predict(&fit.state, model.horizon, &[])?;

    assert_eq!(forecast.point, [7.5, 7.75, 7.875]);
    Ok(())
}

#[test]
fn updating_regression_preserves_the_effect_of_future_inputs() {
    let x = quarterly_sales().to_vec();
    let y: Vec<_> = x.iter().map(|value| 3. * value + 1.).collect();
    let future = [vec![1., 2., 3.]];

    for (kind, order) in [
        ("ARIMA", [0, 0, 0]),
        ("ARIMA", [2, 0, 0]),
        ("AutoRegressive", [0, 0, 0]),
        ("PolynomialTrend", [0, 0, 0]),
        ("SplineTrend", [0, 0, 0]),
    ] {
        let model = Spec {
            order,
            degree: 1,
            with_intercept: true,
            n_knots: 4,
            ..quarterly_model(kind)
        };
        let case = format!("{kind} {order:?}");
        let initial = model.fit(&y[..55], &[x[..55].to_vec()], None).expect(&case);

        let updated = model
            .fit(&y, std::slice::from_ref(&x), Some(&initial.state))
            .expect(&case);
        let forecast = model.predict(&updated.state, 3, &future).expect(&case);

        assert_eq!(
            updated.state.coefficients, initial.state.coefficients,
            "{case}"
        );
        assert_values(&forecast.covariates, &[3., 6., 9.], 1e-8, &case);
        assert_values(&forecast.point, &[4., 7., 10.], 1e-8, &case);
    }
}

#[track_caller]
fn assert_error<T>(result: Result<T>, reason: &str) {
    let message = result
        .err()
        .expect("expected the model to reject the input");
    assert!(
        message.contains(reason),
        "expected {reason:?} in {message:?}"
    );
}

#[test]
fn fitting_requires_a_nonempty_finite_target() {
    let model = quarterly_model("Naive");

    for y in [&[][..], &[f64::NAN]] {
        assert_error(model.fit(y, &[], None), "target must contain finite values");
    }
}

#[test]
fn training_regressors_must_span_the_history() {
    let model = quarterly_model("Naive");

    assert_error(
        model.fit(&[1., 2.], &[vec![2.]], None),
        "complete and finite",
    );
}

#[test]
fn forecasting_rejects_nonfinite_regressors() -> Result<()> {
    let model = quarterly_model("Naive");
    let fit = model.fit(&[1., 2.], &[], None)?;

    let result = model.predict(&fit.state, 2, &[vec![1., f64::INFINITY]]);

    assert_error(result, "finite over the horizon");
    Ok(())
}

#[test]
fn propagation_requires_a_complete_path() -> Result<()> {
    let model = quarterly_model("Naive");
    let fit = model.fit(&[1., 2.], &[], None)?;

    let result = model.propagate(&fit.state, &mut [1., 2.]);

    assert_error(result, "incomplete sample trajectories");
    Ok(())
}

#[test]
fn one_observation_is_too_short_for_lagged_models() {
    for (kind, reason) in [
        ("SeasonalNaive", "at least 4 observations"),
        ("AutoRegressive", "lags must be shorter"),
        ("RandomWalkWithDrift", "two observations"),
        ("ARIMA", "more training observations"),
    ] {
        assert_error(quarterly_model(kind).fit(&[1.], &[], None), reason);
    }
}

#[test]
fn fit_rejects_an_unknown_model() {
    let model = quarterly_model("unknown");

    assert_error(model.fit(&[1.], &[], None), "unknown statistical model");
}

#[test]
fn croston_requires_nonnegative_demand() {
    let model = quarterly_model("Croston");

    assert_error(model.fit(&[-1., 2.], &[], None), "non-negative");
}
