//! Seasonal-trend decomposition with local linear smoothers for STLForecast.
use crate::mstl::{backfit, Seasonal};
use crate::Result;

/// Reweight large residuals using a bisquare cutoff at six times the median.
fn bisquare(residuals: &mut [f64], weights: &mut [f64]) {
    let n = residuals.len();
    weights.copy_from_slice(residuals);
    residuals.select_nth_unstable_by(n / 2, f64::total_cmp);
    let upper = residuals[n / 2];
    let lower = if n.is_multiple_of(2) {
        residuals[..n / 2].iter().copied().fold(0., f64::max)
    } else {
        upper
    };
    let cutoff = 3. * (lower + upper);
    for w in weights {
        *w = if cutoff == 0. || *w <= 0.001 * cutoff {
            1.
        } else if *w > 0.999 * cutoff {
            0.
        } else {
            (1. - (*w / cutoff).powi(2)).powi(2)
        };
    }
}

/// Extract just the seasonal component with the standard seven-point smoother.
pub fn seasonal(y: &[f64], season: usize, inner: usize, outer: usize) -> Result<Vec<f64>> {
    Ok(components(y, season, 7, inner, outer)?.1)
}

/// Estimate the trend and seasonal cycles. Each outer pass updates robustness weights.
pub fn components(
    y: &[f64],
    season: usize,
    seasonal: usize,
    inner: usize,
    outer: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    if season < 2 || season > y.len() || y.iter().any(|v| !v.is_finite()) {
        return Err("STLForecast needs at least one complete season of finite observations".into());
    }
    if seasonal < 3 || seasonal.is_multiple_of(2) || inner == 0 {
        return Err("STL requires an odd seasonal span >= 3 and positive inner iterations".into());
    }
    let mut trend = vec![0.; y.len()];
    let mut component = vec![0.; y.len()];
    let mut residuals = vec![0.; y.len()];
    let mut weights = vec![1.; y.len()];
    for pass in 0..=outer {
        if pass != 0 {
            for i in 0..y.len() {
                residuals[i] = (y[i] - (trend[i] + component[i])).abs();
            }
            bisquare(&mut residuals, &mut weights);
        }
        let smoother = Seasonal::Linear {
            span: seasonal,
            weights: &weights,
        };
        backfit(y, season, &mut component, &mut trend, smoother, inner);
    }
    Ok((trend, component))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stl_matches_statsmodels_0_15() {
        let y = [
            2., 3., 5., 4., 3., 4., 7., 6., 4., 6., 10., 5., 9., 8., 12., 10., 5., 9., 14., 11.,
        ];
        for (inner, outer, expected) in [
            (
                5,
                0,
                [
                    -2.821412589113,
                    -0.793468907485,
                    3.800589320953,
                    0.470306930290,
                ],
            ),
            (
                2,
                15,
                [
                    -3.592103281966,
                    -0.710025814981,
                    3.914765704626,
                    0.810100345039,
                ],
            ),
        ] {
            let values = seasonal(&y, 4, inner, outer).unwrap();
            for (value, target) in values[16..].iter().zip(expected) {
                assert!((value - target).abs() < 1e-9, "{values:?}");
            }
        }
    }
}
