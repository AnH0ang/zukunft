//! Closed-form examples of the Gaussian update and prediction recursions.
use zukunft_core::kalman::{Prior, System};

fn scalar() -> (System, Prior) {
    (
        System {
            transition: vec![0.5],
            design: vec![1.],
            state_cov: vec![3.],
            obs_cov: vec![0.],
            state_intercept: vec![],
            obs_intercept: vec![],
        },
        Prior {
            mean: vec![0.],
            covariance: vec![4.],
        },
    )
}

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-12, "expected {b}, got {a}");
}

#[test]
fn ar_one_filter_carries_the_correct_horizon_prior() {
    let (system, prior) = scalar();
    let out = system.run(prior, Some(&[2., 4.]), 2, 1, true).unwrap();
    assert_eq!(out.fitted, [0., 1.]);
    assert_eq!(out.variance, [4., 3.]);
    close(out.loss, 0.5 * ((std::f64::consts::TAU * 3.).ln() + 3.));
    let future = system.run(out.next, None, 3, 0, true).unwrap();
    assert_eq!(future.fitted, [2., 1., 0.5]);
    assert_eq!(future.variance, [3., 3.75, 3.9375]);
}

#[test]
fn joint_observations_condition_the_same_latent_state() {
    // The innovation covariance is [[2, 1], [1, 2]] with determinant 3.
    // The posterior mean and variance of the common signal are 2 and 1/3.
    let system = System {
        transition: vec![1.],
        design: vec![1., 1.],
        state_cov: vec![0.],
        obs_cov: vec![1., 0., 0., 1.],
        state_intercept: vec![0.5],
        obs_intercept: vec![0.25, -0.75],
    };
    let prior = Prior {
        mean: vec![-0.5],
        covariance: vec![1.],
    };
    let out = system.run(prior, Some(&[2.25, 3.25]), 1, 0, false).unwrap();
    assert!(out.fitted.is_empty() && out.variance.is_empty());
    close(out.next.mean[0], 2.);
    close(out.next.covariance[0], 1. / 3.);
    close(
        out.loss,
        std::f64::consts::TAU.ln() + 0.5 * (3_f64.ln() + 8.),
    );
}

#[test]
fn invalid_dimensions_and_degenerate_innovations_are_errors() {
    let (mut system, prior) = scalar();
    system.obs_intercept = vec![1., 1.];
    assert!(system.run(prior, None, 3, 0, true).is_err());
    let (system, mut prior) = scalar();
    prior.covariance[0] = 0.;
    assert!(system.run(prior, Some(&[2.]), 1, 0, true).is_err());
}
