//! Start the power transformation with Guerrero's seasonal variation criterion.
//! The scale and stopping constants follow CoreForecast's bounded Brent search.
use crate::numerics::mean;

pub(super) fn guerrero(y: &[f64], period: usize) -> f64 {
    if y.len() <= 2 * period {
        return 1.;
    }
    let blocks: Vec<_> = y[y.len() % period..]
        .chunks_exact(period)
        .map(|w| {
            let center = mean(w);
            let ss = w
                .iter()
                .fold(0., |s, x| (x - center).mul_add(x - center, s));
            (pxfm::f_log(center), (ss / (period - 1) as f64).sqrt())
        })
        .collect();
    brent(|power| {
        if period == 1 {
            return f64::MAX;
        }
        let scaled: Vec<_> = blocks
            .iter()
            .map(|(log, sd)| sd / pxfm::f_exp(log * (1. - power)))
            .collect();
        // Match the four independent accumulators of the seasonal CV reduction.
        // Small changes to the starting power can change the simplex trajectory.
        let sum = |add: fn(f64, f64, f64) -> f64, center: f64| {
            let mut lanes = [0.; 4];
            let (chunks, rest) = scaled.as_chunks::<4>();
            for group in chunks {
                for (lane, &x) in lanes.iter_mut().zip(group) {
                    *lane = add(*lane, x, center);
                }
            }
            for &x in rest {
                lanes[0] = add(lanes[0], x, center);
            }
            (lanes[0] + lanes[1]) + (lanes[2] + lanes[3])
        };
        let m = sum(|s, x, _| s + x, 0.) / scaled.len() as f64;
        let ss = sum(|s, x, m| (x - m).mul_add(x - m, s), m);
        (ss / (scaled.len() - 1) as f64).sqrt() / m
    })
}

fn brent(f: impl Fn(f64) -> f64) -> f64 {
    const R: f64 = 0.3819660;
    let (mut lo, mut hi) = (0., 1.);
    let (mut x, mut w, mut v) = (R, R, R);
    let mut fx = f(x);
    let (mut fw, mut fv) = (fx, fx);
    let (mut step, mut span) = (0f64, 0f64);
    for _ in 0..100 {
        let mid = (lo + hi) * 0.5;
        let tol = f64::EPSILON.sqrt() * x.abs() + f64::EPSILON.sqrt().sqrt() / 3.;
        if (x - mid).abs() <= 2. * tol - (hi - lo) * 0.5 {
            break;
        }
        let mut interpolate = false;
        if span.abs() > tol {
            let r = (x - w) * (fx - fv);
            let q = (x - v) * (fx - fw);
            let p = (x - v) * q - (x - w) * r;
            let q = 2. * (q - r);
            let p = if q > 0. { -p } else { p };
            let q = q.abs();
            if p.abs() < (q * 0.5 * span).abs() && p > q * (lo - x) && p < q * (hi - x) {
                interpolate = true;
                span = step;
                step = p / q;
                let u = x + step;
                if u - lo < 2. * tol || hi - u < 2. * tol {
                    step = if x >= mid { -tol } else { tol };
                }
            }
        }
        if !interpolate {
            span = if x < mid { hi - x } else { lo - x };
            step = R * span;
        }
        let u = x + if step.abs() >= tol {
            step
        } else if step > 0. {
            tol
        } else {
            -tol
        };
        let fu = f(u);
        if fu <= fx {
            if u < x {
                hi = x;
            } else {
                lo = x;
            }
            (v, fv) = (w, fw);
            (w, fw) = (x, fx);
            (x, fx) = (u, fu);
        } else {
            if u < x {
                lo = u;
            } else {
                hi = u;
            }
            if fu <= fw || w == x {
                (v, fv) = (w, fw);
                (w, fw) = (u, fu);
            } else if fu <= fv || v == x || v == w {
                (v, fv) = (u, fu);
            }
        }
    }
    x
}

/// Classical Nelder-Mead in scaled coordinates. Stop when both the objective
/// range and the full simplex diameter are below the absolute tolerance.
pub(super) fn simplex(initial: Vec<f64>, cost: impl Fn(&[f64]) -> f64) -> (f64, Vec<f64>) {
    let n = initial.len();
    let mut vertices = vec![(cost(&initial), initial.clone())];
    for i in 0..n {
        let mut x = initial.clone();
        x[i] = if x[i] == 0. { 0.00025 } else { x[i] * 1.05 };
        vertices.push((cost(&x), x));
    }
    let mut center = vec![0.; n];
    for _ in 1..100 * n * n {
        vertices.sort_by(|a, b| a.0.total_cmp(&b.0));
        let best = &vertices[0];
        let worst = &vertices[n];
        if best.0 == f64::NEG_INFINITY
            || (worst.0 - best.0 <= 1e-4
                && vertices[1..]
                    .iter()
                    .all(|(_, v)| v.iter().zip(&best.1).all(|(x, y)| (x - y).abs() <= 1e-4)))
        {
            break;
        }
        for (i, c) in center.iter_mut().enumerate() {
            *c = vertices[..n].iter().map(|v| v.1[i]).sum::<f64>() / n as f64;
        }
        let candidate = |distance: f64| {
            let x: Vec<_> = center
                .iter()
                .zip(&worst.1)
                .map(|(c, v)| (1. + distance) * c - distance * v)
                .collect();
            (cost(&x), x)
        };
        let reflection = candidate(1.);
        if reflection.0 < best.0 {
            let expanded = candidate(2.);
            vertices[n] = if expanded.0 < reflection.0 {
                expanded
            } else {
                reflection
            };
        } else if reflection.0 < vertices[n - 1].0 {
            vertices[n] = reflection;
        } else {
            let outside = reflection.0 < worst.0;
            let contracted = candidate(if outside { 0.5 } else { -0.5 });
            if (outside && contracted.0 <= reflection.0) || (!outside && contracted.0 < worst.0) {
                vertices[n] = contracted;
            } else {
                let (head, rest) = vertices.split_at_mut(1);
                for (value, v) in rest {
                    for (x, b) in v.iter_mut().zip(&head[0].1) {
                        *x = *b + 0.5 * (*x - b);
                    }
                    *value = cost(v);
                }
            }
        }
    }
    vertices
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap()
}
