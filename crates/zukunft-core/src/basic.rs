//! Baselines, simple and seasonal exponential smoothing and intermittent demand.
use crate::numerics::{golden, mean};
use crate::{Fit, Forecast, Result, Spec, State};

fn smooth(y: &[f64], alpha: f64) -> (f64, f64) {
    // Preserve fused rounding. Near a flat optimum a single ulp changes the search branch.
    let mut level = alpha.mul_add(y[0], (1. - alpha) * y[0]);
    let mut loss = 0.;
    for &v in &y[1..] {
        loss = (v - level).mul_add(v - level, loss);
        level = alpha.mul_add(v, (1. - alpha) * level);
    }
    (level, loss)
}

fn optimized(y: &[f64], low: f64, high: f64) -> f64 {
    golden(low, high, |a| smooth(y, a).1)
}

fn aggregate(y: &[f64], max: usize, all_levels: bool) -> f64 {
    let start = if all_levels { 1 } else { max };
    let mut total = 0.;
    for k in start..=max {
        let chunks: Vec<f64> = y[y.len() % k..]
            .chunks_exact(k)
            .map(|a| a.iter().sum())
            .collect();
        let a = optimized(&chunks, 0.1, 0.3);
        total += smooth(&chunks, a).0 / k as f64;
    }
    total / (max + 1 - start) as f64
}

// Forecaster.fit may postpone the expensive optimized fit of every prefix.
// Fit the final size and interval on the same positive observations and gaps.
fn croston_point(y: &[f64], state: &mut State) {
    // With no gaps the interval is always one. Smooth the input slice directly.
    if y.iter().all(|&x| x > 0.) {
        state.levels.push(smooth(y, optimized(y, 0.1, 0.3)).0);
        return;
    }
    let mut amounts = Vec::with_capacity(y.len());
    let mut gaps = Vec::with_capacity(y.len());
    let mut last = 0;
    for (i, &v) in y.iter().enumerate() {
        if v > 0. {
            amounts.push(v);
            gaps.push((i + 1 - last) as f64);
            last = i + 1;
        }
    }
    let estimate = |values: &[f64]| {
        if values.iter().all(|&x| x == values[0]) {
            values[0]
        } else {
            smooth(values, optimized(values, 0.1, 0.3)).0
        }
    };
    let point = if amounts.is_empty() {
        0.
    } else {
        estimate(&amounts) / estimate(&gaps)
    };
    state.levels.push(point);
}

fn intermittent(spec: &Spec, y: &[f64], state: &mut State, fitted: &mut [f64]) -> Result<()> {
    if y.iter().any(|&v| v < 0.) {
        return Err("intermittent demand must be non-negative".into());
    }
    if spec.defer_fitted && spec.kind == "Croston" && spec.method == "optimized" {
        croston_point(y, state);
        return Ok(());
    }
    let mut amounts = Vec::new();
    let mut gaps = Vec::new();
    let (mut size, mut interval, mut last) = (0., 1., 0);
    let mut p = f64::from(y[0] > 0.);
    let mut point = 0.;
    let (a, b) = (spec.alpha.unwrap_or(0.1), spec.beta.unwrap_or(0.1));
    for (i, &v) in y.iter().enumerate() {
        if i > 0 {
            fitted[i] = point;
        }
        p = b * f64::from(v > 0.) + (1. - b) * p;
        if v > 0. {
            let gap = (i + 1 - last) as f64;
            last = i + 1;
            amounts.push(v);
            gaps.push(gap);
            if amounts.len() == 1 {
                size = v;
                interval = gap;
            } else if spec.method == "optimized" {
                size = smooth(&amounts, optimized(&amounts, 0.1, 0.3)).0;
                interval = smooth(&gaps, optimized(&gaps, 0.1, 0.3)).0;
            } else {
                size += a * (v - size);
                interval += a * (gap - interval);
            }
        }
        if last == 0 {
            continue;
        }
        point = match spec.kind.as_str() {
            "TSB" => p * size,
            "Croston" => {
                size / interval
                    * if spec.method == "sba" {
                        1. - a / 2.
                    } else {
                        1.
                    }
            }
            _ => {
                let mean_gap = last as f64 / amounts.len() as f64;
                let k = if spec.kind == "IMAPA" && i + 1 < y.len() {
                    mean_gap.round()
                } else {
                    mean_gap.round_ties_even()
                } as usize;
                aggregate(&y[..=i], k, spec.kind == "IMAPA")
            }
        };
    }
    state.params = vec![a, b, size, interval, p];
    state.levels.push(point);
    Ok(())
}

pub(super) fn fit(spec: &Spec, y: &[f64], previous: Option<&State>) -> Result<Fit> {
    let n = y.len();
    let deferred = spec.defer_fitted && spec.kind == "Croston" && spec.method == "optimized";
    let mut fitted = vec![f64::NAN; if deferred { 0 } else { n }];
    let mut state = State {
        selected: spec.kind.clone(),
        ..State::default()
    };
    let period = if spec.kind.starts_with("Seasonal") {
        spec.period()
    } else {
        1
    };
    let window = spec.window.max(1);
    let needed = period.saturating_mul(window);
    if n < needed {
        return Err(format!(
            "need at least {needed} observations; use a shorter window or a fallback"
        ));
    }
    match spec.kind.as_str() {
        "Constant" | "HistoricAverage" => {
            let level = if spec.kind == "Constant" {
                spec.value.unwrap_or(f64::NAN)
            } else {
                mean(y)
            };
            fitted.fill(level);
            state.levels.push(level);
        }
        "SeasonalAverage" => {
            for phase in 0..period {
                let values = y[phase..].iter().step_by(period);
                let level = values.clone().sum::<f64>() / values.len() as f64;
                state.levels.push(level);
                for estimate in fitted[phase..].iter_mut().step_by(period) {
                    *estimate = level;
                }
            }
            state.levels.rotate_left(n % period);
        }
        "RandomWalkWithDrift" => {
            if n < 2 {
                return Err("drift requires two observations".into());
            }
            state.drift =
                previous.map_or_else(|| (y[n - 1] - y[0]) / (n - 1) as f64, |old| old.drift);
            state.levels.push(y[n - 1]);
            for i in 1..n {
                fitted[i] = y[i - 1] + state.drift;
            }
            state.params.push(state.drift);
        }
        "Naive" | "SeasonalNaive" | "WindowAverage" | "SeasonalWindowAverage" => {
            let mut totals = vec![0.; period];
            for i in 0..n {
                let sum = &mut totals[i % period];
                if i >= needed {
                    fitted[i] = *sum / window as f64;
                    *sum -= y[i - needed];
                }
                *sum += y[i];
            }
            totals.rotate_left(n % period);
            state.levels = totals.into_iter().map(|s| s / window as f64).collect();
        }
        "SimpleExponentialSmoothing" | "SeasonalExponentialSmoothing" => {
            for j in 0..period {
                let start = j + n % period;
                let values: Vec<_> = y[start..].iter().step_by(period).copied().collect();
                let a = spec
                    .alpha
                    .or_else(|| {
                        previous.map(|s| s.params[(start + period - s.n % period) % period])
                    })
                    .unwrap_or_else(|| optimized(&values, 0.01, 0.99));
                let mut level = values[0];
                for (i, &value) in values.iter().enumerate().skip(1) {
                    fitted[start + i * period] = level;
                    level = a * value + (1. - a) * level;
                }
                state.params.push(a);
                state.levels.push(level);
            }
        }
        "Croston" | "ADIDA" | "IMAPA" | "TSB" => intermittent(spec, y, &mut state, &mut fitted)?,
        _ => return Err(format!("unknown statistical model {}", spec.kind)),
    }
    Ok(Fit::new(y, state, fitted))
}

pub(super) fn predict(spec: &Spec, s: &State, h: usize) -> Result<Forecast> {
    let p = s.levels.len();
    let mut out = Forecast::new(vec![0.; h], s.sigma);
    let center = mean(&s.levels);
    for i in 0..h {
        let k = (i + 1) as f64;
        out.point[i] = s.levels[i % p] + s.drift * k;
        if p > 1 {
            out.seasonal[i] = s.levels[i % p] - center;
        }
        let factor = match spec.kind.as_str() {
            "Naive" | "SeasonalNaive" => (i / p + 1) as f64,
            "RandomWalkWithDrift" => k * (1. + k / (s.n - 1) as f64),
            "HistoricAverage" => 1. + 1. / s.n as f64,
            "SeasonalAverage" => {
                let phase = (s.n + i) % p;
                1. + 1. / (s.n - phase).div_ceil(p) as f64
            }
            "SimpleExponentialSmoothing" | "SeasonalExponentialSmoothing" => {
                1. + (i / p) as f64 * s.params[i % p].powi(2)
            }
            "Constant" => 0.,
            _ => 1.,
        };
        out.sd[i] *= factor.sqrt();
    }
    Ok(out)
}

pub(super) fn propagate(spec: &Spec, s: &State, paths: std::slice::ChunksMut<'_, f64>) {
    use crate::numerics::integrate;
    match spec.kind.as_str() {
        "Naive" | "RandomWalkWithDrift" => paths.for_each(|path| integrate(path, 1)),
        "SeasonalNaive" => paths.for_each(|path| integrate(path, spec.period())),
        "SimpleExponentialSmoothing" | "SeasonalExponentialSmoothing" => {
            for path in paths {
                let mut delta = vec![0.; s.params.len()];
                for (i, e) in path.iter_mut().enumerate() {
                    let j = i % s.params.len();
                    let residual = *e;
                    *e += delta[j];
                    delta[j] += s.params[j] * residual;
                }
            }
        }
        _ => (),
    }
}

#[cfg(test)]
mod tests {
    use crate::{Model, Spec};

    #[test]
    fn seasonal_windows_roll_forward_one_phase_at_a_time() {
        let model = Spec {
            kind: "SeasonalWindowAverage".into(),
            periods: vec![2],
            window: 2,
            ..Default::default()
        };
        let history = [1., 2., 3., 4., 5.];

        let fit = model.fit(&history, &[], None).unwrap();
        let forecast = model.predict(&fit.state, 3, &[]).unwrap();

        // Before the last observation the odd phase contains 1 and 3.
        assert_eq!(fit.fitted[4], 2.);
        assert_eq!(forecast.point, [3., 4., 3.]);
    }

    #[test]
    fn exponential_smoothing_updates_the_level_after_each_prediction() {
        let model = Spec {
            kind: "SimpleExponentialSmoothing".into(),
            alpha: Some(0.5),
            ..Default::default()
        };

        let fit = model.fit(&[2., 4., 6.], &[], None).unwrap();

        assert_eq!(fit.fitted[1..], [2., 3.]);
        assert_eq!(fit.state.levels, [4.5]);
    }

    #[test]
    fn croston_smooths_positive_sizes_and_intervals_separately() {
        let model = Spec {
            kind: "Croston".into(),
            ..Default::default()
        };

        let fit = model.fit(&[0., 0., 4., 0., 2.], &[], None).unwrap();

        assert_eq!(fit.fitted[3..], [4. / 3.; 2]);
        // A weight of 0.1 moves the size from 4 to 3.8 and the gap from 3 to 2.9.
        assert!((fit.state.levels[0] - 3.8 / 2.9).abs() < 1e-12);
    }
}
