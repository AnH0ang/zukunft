//! Shared calculations for local smoothers. The parameter search and classical
//! decomposition follow StatsForecast 2.1.1 (Apache-2.0) and statsmodels.
use crate::numerics::mean;

/// Centered moving average decomposition. Even periods need two half weights.
pub fn seasonal(y: &[f64], period: usize, multiply: bool) -> Vec<f64> {
    let half = period / 2;
    let mut cycle = vec![0.; period];
    let mut count = vec![0; period];
    for (i, w) in y.windows(2 * half + 1).enumerate() {
        let edges = if period.is_multiple_of(2) { 0.5 } else { 1. };
        let trend =
            (edges * (w[0] + w[2 * half]) + w[1..2 * half].iter().sum::<f64>()) / period as f64;
        let phase = (i + half) % period;
        cycle[phase] += if multiply {
            w[half] / trend
        } else {
            w[half] - trend
        };
        count[phase] += 1;
    }
    for (v, n) in cycle.iter_mut().zip(count) {
        *v /= n as f64;
    }
    let center = mean(&cycle);
    for v in &mut cycle {
        *v = if multiply { *v / center } else { *v - center };
    }
    cycle
}

/// Bounded Nelder–Mead with Gao–Han adaptation of the reflection simplex.
/// The stopping test uses the population standard deviation of its costs.
pub fn minimize(
    x0: &[f64],
    bounds: &[(f64, f64)],
    adaptive: bool,
    tolerance: f64,
    limit: usize,
    f: impl Fn(&[f64]) -> f64,
) -> (Vec<f64>, f64) {
    let n = x0.len();
    let dim = n as f64;
    let (expand, contract, shrink) = if adaptive {
        (1. + 2. / dim, 0.75 - 0.5 / dim, 1. - 1. / dim)
    } else {
        (2., 0.5, 0.5)
    };
    let clamp = |v: &mut [f64]| {
        for (z, &(lo, hi)) in v.iter_mut().zip(bounds) {
            *z = z.clamp(lo, hi);
        }
    };
    let mut initial = x0.to_vec();
    clamp(&mut initial);
    let mut bank = vec![initial; n + 1];
    for (i, vertex) in bank.iter_mut().take(n).enumerate() {
        vertex[i] = if vertex[i] == 0. {
            1e-4
        } else {
            1.05 * vertex[i]
        };
        clamp(vertex);
    }
    let mut costs: Vec<_> = bank.iter().map(|x| f(x)).collect();
    let mut center = vec![0.; n];
    let mut proposal = vec![0.; n];
    let mut trial = vec![0.; n];
    let mut rank = (0..=n).collect::<Vec<_>>();
    let mut best = 0;
    for _ in 0..limit {
        for (i, position) in rank.iter_mut().enumerate() {
            *position = i;
        }
        rank.sort_by(|&i, &j| costs[i].total_cmp(&costs[j]));
        best = rank[0];
        let tail = rank[n];
        let average = mean(&costs);
        let variance = costs.iter().map(|x| (x - average).powi(2)).sum::<f64>() / (dim + 1.);
        if variance < tolerance.powi(2) || !costs[best].is_finite() {
            break;
        }
        center.fill(0.);
        for v in &bank {
            for (c, x) in center.iter_mut().zip(v) {
                *c += x;
            }
        }
        for j in 0..n {
            center[j] = (center[j] - bank[tail][j]) / dim;
            proposal[j] = center[j] + (center[j] - bank[tail][j]);
        }
        clamp(&mut proposal);
        let first = f(&proposal);
        let farther = first < costs[best];
        let outside = first < costs[tail];
        if !farther && first < costs[rank[n - 1]] {
            costs[tail] = first;
            bank[tail].copy_from_slice(&proposal);
            continue;
        }
        let rate = if farther {
            expand
        } else if outside {
            contract
        } else {
            -contract
        };
        for j in 0..n {
            trial[j] = rate.mul_add(proposal[j] - center[j], center[j]);
        }
        clamp(&mut trial);
        let second = f(&trial);
        if farther {
            if second < first {
                costs[tail] = second;
                bank[tail].copy_from_slice(&trial);
            } else {
                costs[tail] = first;
                bank[tail].copy_from_slice(&proposal);
            }
        } else if (outside && second <= first) || (!outside && second < costs[tail]) {
            costs[tail] = second;
            bank[tail].copy_from_slice(&trial);
        } else {
            for i in 0..=n {
                if i == best {
                    continue;
                }
                for j in 0..n {
                    bank[i][j] = shrink.mul_add(bank[i][j] - bank[best][j], bank[best][j]);
                }
                clamp(&mut bank[i]);
                costs[i] = f(&bank[i]);
            }
        }
    }
    (bank.swap_remove(best), costs[best])
}

#[cfg(test)]
mod tests {
    use super::{minimize, seasonal};

    #[test]
    fn bounded_minimum_clamps_only_the_constrained_coordinate() {
        let bounds = [(0., 1.), (-5., 5.)];
        let loss = |x: &[f64]| (x[0] - 2.).powi(2) + (x[1] - 1.).powi(2);

        let (point, _) = minimize(&[0., 2.], &bounds, true, 1e-12, 500, loss);

        assert_eq!(point[0], 1.);
        assert!((point[1] - 1.).abs() < 1e-5);
    }

    #[test]
    fn quarterly_effects_are_centered_at_zero_or_one() {
        let history = [1., 2., 3., 4.].repeat(5);
        for (multiplicative, expected) in [
            (false, [-1.5, -0.5, 0.5, 1.5]),
            (true, [0.4, 0.8, 1.2, 1.6]),
        ] {
            let effects = seasonal(&history, 4, multiplicative);
            assert_eq!(effects, expected, "multiplicative={multiplicative}");
        }
    }
}
