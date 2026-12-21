//! Inverse-Hessian BFGS optimization with a safeguarded line search.
use nalgebra::{DMatrix, DVector};

pub fn bfgs(initial: &[f64], f: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    let n = initial.len();
    if n == 0 {
        return vec![];
    }
    let mut x = DVector::from_column_slice(initial);
    let mut h = DMatrix::<f64>::identity(n, n);
    let mut value = f(initial);
    if !value.is_finite() {
        return x.as_slice().to_vec();
    }
    let gradient = |point: &DVector<f64>, base: f64| {
        let mut values = point.clone();
        let mut g = DVector::zeros(n);
        for j in 0..n {
            let before = point[j];
            values[j] = before + 1.4901161193847656e-8;
            g[j] = (f(values.as_slice()) - base) / (values[j] - before);
            values[j] = before;
        }
        g
    };
    let mut g = gradient(&x, value);
    let mut decrease = g.norm() / 2.;
    for _ in 0..100 {
        if g.amax() < 1e-8 {
            break;
        }
        let direction = -(&h * &g);
        let slope = direction.dot(&g);
        if slope >= 0. || !slope.is_finite() {
            break;
        }
        let mut scale = (-2.02 * decrease / slope).min(1.);
        let mut upper = f64::INFINITY;
        let mut lower = 0.;
        let mut accepted = None;
        for _ in 0..25 {
            let candidate = &x + scale * &direction;
            let v = f(candidate.as_slice());
            if !v.is_finite() || v > value + 1e-4 * scale * slope {
                upper = scale;
                let quadratic = if v.is_finite() {
                    -slope * scale * scale / (2. * (v - value - scale * slope))
                } else {
                    0.
                };
                let width = upper - lower;
                scale = if quadratic > lower + 0.1 * width && quadratic < upper - 0.1 * width {
                    quadratic
                } else {
                    lower + 0.5 * width
                };
                continue;
            }
            let grad = gradient(&candidate, v);
            let d = grad.dot(&direction);
            if d.abs() <= -0.9 * slope || (scale < 1e-9 && v < value) {
                accepted = Some((candidate, v, grad));
                break;
            }
            if d < 0. {
                lower = scale;
            } else {
                upper = scale;
            }
            scale = if upper.is_finite() {
                (lower + upper) / 2.
            } else {
                scale * 4.
            };
        }
        let Some((next, new_value, new_gradient)) = accepted else {
            break;
        };
        let s = &next - &x;
        let y = &new_gradient - &g;
        let sy = s.dot(&y);
        if sy > 0. {
            let t = &h * &y;
            let c = (1. + y.dot(&t) / sy) / sy;
            for i in 0..n {
                for j in 0..n {
                    h[(i, j)] += c * s[i] * s[j] - (t[i] * s[j] + s[i] * t[j]) / sy;
                }
            }
        }
        decrease = value - new_value;
        x = next;
        g = new_gradient;
        value = new_value;
        if decrease <= f64::EPSILON {
            break;
        }
    }
    x.as_slice().to_vec()
}
