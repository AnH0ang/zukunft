//! Arps production rates and their integrals for arbitrary elapsed times.
use crate::Result;

fn evaluate(t: f64, qi: f64, decline: f64, exponent: f64, cumulative: bool) -> f64 {
    // log1p and expm1 keep the limiting shapes accurate for b near 0 or 1.
    let z = if exponent == 0. {
        decline * t
    } else {
        (exponent * decline * t).ln_1p() / exponent
    };
    if !cumulative {
        qi * (-z).exp()
    } else if exponent == 1. {
        qi * z / decline
    } else {
        qi * ((exponent - 1.) * z).exp_m1() / ((exponent - 1.) * decline)
    }
}

/// Evaluate one fitted parameter vector or a batch of parameter draws.
pub fn curves(times: &[f64], params: &[Vec<f64>], cumulative: bool) -> Result<Vec<Vec<f64>>> {
    params
        .iter()
        .map(|row| {
            let &[qi, decline, exponent] = row.as_slice() else {
                return Err("Arps requires a rate, decline and exponent".into());
            };
            if !qi.is_finite()
                || !decline.is_finite()
                || !exponent.is_finite()
                || qi < 0.
                || decline <= 0.
                || exponent < 0.
            {
                return Err("Invalid Arps curve parameters".into());
            }
            Ok(times
                .iter()
                .map(|&t| evaluate(t, qi, decline, exponent, cumulative))
                .collect())
        })
        .collect()
}
