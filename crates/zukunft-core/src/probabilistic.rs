//! Empirical copula reordering for bottom-up reconciliation.
use crate::Result;

/// Reorder sibling subtree totals according to historical residual ranks.
/// The input layout is (leaf, step, sample), with one rank reference per
/// group and sample. Moving each subtree as a unit preserves its joint draws.
pub fn permute_samples(
    mut draws: Vec<f64>,
    ranks: &[f64],
    groups: &[usize],
    n: usize,
) -> Result<Vec<f64>> {
    let width = n.checked_mul(groups.len()).unwrap_or_default();
    if width == 0
        || draws.is_empty()
        || !draws.len().is_multiple_of(width)
        || !ranks.len().is_multiple_of(n)
        || !draws.iter().chain(ranks).all(|x| x.is_finite())
    {
        return Err("invalid PERMBU draws or ranks".into());
    }
    let h = draws.len() / width;
    let mut members = vec![Vec::new(); ranks.len() / n];
    for (leaf, &group) in groups.iter().enumerate() {
        let Some(nodes) = members.get_mut(group) else {
            return Err("invalid PERMBU group".into());
        };
        nodes.push(leaf);
    }
    let mut total = vec![0.; n];
    let mut reordered = vec![0.; n];
    for (leaves, reference) in members.iter().zip(ranks.chunks_exact(n)) {
        let mut target: Vec<_> = (0..n).collect();
        target.sort_by(|&a, &b| reference[a].total_cmp(&reference[b]));
        for step in 0..h {
            total.fill(0.);
            let range = |leaf: usize| {
                let start = (leaf * h + step) * n;
                start..start + n
            };
            for &leaf in leaves {
                for (sum, &x) in total.iter_mut().zip(&draws[range(leaf)]) {
                    *sum += x;
                }
            }
            let mut source: Vec<_> = (0..n).collect();
            source.sort_by(|&a, &b| total[a].total_cmp(&total[b]));
            for &leaf in leaves {
                let values = &mut draws[range(leaf)];
                for (&from, &to) in source.iter().zip(&target) {
                    reordered[to] = values[from];
                }
                values.copy_from_slice(&reordered);
            }
        }
    }
    Ok(draws)
}

#[cfg(test)]
mod tests {
    use super::permute_samples;

    #[test]
    fn reorder_whole_subtrees() {
        let draws = vec![1., 3., 2., 4., 7., 8., 7., 3., 5.];
        let ranks = [3., 1., 2., 2., 1., 3.];
        let result = permute_samples(draws, &ranks, &[0, 0, 1], 3).unwrap();
        assert_eq!(result, [2., 1., 3., 8., 4., 7., 5., 3., 7.]);
    }

    #[test]
    fn invalid_groups_or_incomplete_samples_are_rejected() {
        assert!(permute_samples(vec![1.], &[2.], &[1], 1).is_err());
        assert!(permute_samples(vec![1.], &[2.], &[0], 2).is_err());
        assert!(permute_samples(vec![], &[], &[], 0).is_err());
    }
}
