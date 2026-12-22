//! Multiple seasonal-trend boosting with robust lines, changepoints and
//! residual smoothing. Parameter conventions follow StatsForecast 2.1.1
//! (Nixtla, Apache-2.0). The fitted state is independent of the horizon.
use crate::numerics::mean;
use crate::{Fit, Forecast, Result, Spec, State};
use nalgebra::{DMatrix, DVector};
use serde::{Deserialize, Serialize};
use std::f64::consts::TAU;

#[derive(Clone, Copy, Serialize, Deserialize)]
struct Config {
    weighted: bool,
    smooth: bool,
    ma: Option<usize>,
    seasonal: bool,
}

impl Config {
    fn label(self) -> String {
        format!(
            "weighted={},smooth={},ma={},seasonal={}",
            self.weighted as u8,
            self.smooth as u8,
            self.ma
                .map_or_else(|| "default".to_owned(), |m| m.to_string()),
            self.seasonal as u8
        )
    }

    fn candidates(period: usize) -> Vec<Self> {
        let mut configs = Vec::new();
        for weighted in [true, false] {
            for smooth in [true, false] {
                for ma in [Some(period), Some(period / 2), None] {
                    if smooth && ma.is_some() {
                        continue;
                    }
                    for seasonal in [false, true] {
                        if !weighted || seasonal {
                            configs.push(Self {
                                weighted,
                                smooth,
                                ma,
                                seasonal,
                            });
                        }
                    }
                }
            }
        }
        configs
    }
}

#[derive(Default)]
struct Line {
    robust: Option<bool>,
    penalty: Option<f64>,
}

fn median(mut values: Vec<f64>) -> f64 {
    let n = values.len();
    let (left, mid, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n.is_multiple_of(2) {
        (*mid + left.iter().copied().fold(f64::NEG_INFINITY, f64::max)) * 0.5
    } else {
        *mid
    }
}

fn variance(y: &[f64]) -> f64 {
    let center = mean(y);
    y.iter().map(|&v| (v - center).powi(2)).sum::<f64>() / y.len() as f64
}

fn line(y: &[f64], robust: bool) -> Vec<f64> {
    let (a, b) = if robust {
        // Each observation has its own median slope. Compute its intercept
        // before taking the two final medians.
        let mut slopes = Vec::with_capacity(y.len());
        let mut offsets = Vec::with_capacity(y.len());
        for (i, &v) in y.iter().enumerate() {
            let slope = median(
                y.iter()
                    .enumerate()
                    .filter(|(j, _)| *j != i)
                    .map(|(j, w)| (w - v) / (j as f64 - i as f64))
                    .collect(),
            );
            slopes.push(slope);
            offsets.push(v - i as f64 * slope);
        }
        (median(offsets), median(slopes))
    } else {
        let n = y.len() as f64;
        let x = n * (n - 1.) / 2.;
        let xx = x * (2. * n - 1.) / 3.;
        let xy = y.iter().enumerate().map(|(i, v)| i as f64 * v).sum::<f64>();
        let total = y.iter().sum::<f64>();
        let slope = (n * xy - x * total) / (n * xx - x * x);
        ((total - slope * x) / n, slope)
    };
    (0..y.len()).map(|i| a + b * i as f64).collect()
}

// The basis consists of continuous linear segments meeting at equally
// spaced knots. Later slopes decay according to the residual at each knot.
fn basis(y: &[f64]) -> Vec<Vec<f64>> {
    let n = y.len();
    let knots = n / 10;
    if knots == 0 {
        return vec![(0..n).map(|i| i as f64).collect()];
    }
    let center = y.iter().map(|v| v - y[0]).sum::<f64>() / n as f64;
    let last = y[n - 1] - y[0];
    let mut end = 0;
    let mut columns = Vec::with_capacity(knots + 1);
    for left in (1..=knots).rev() {
        end += (n - end) / left;
        let value = y[end - 1] - y[0];
        let ratio = if center == 0. { value } else { value / center };
        let decay = ratio.powi(2).clamp(0.001, 0.99);
        let rise = (last - value) * (1. - decay);
        let mut x = Vec::with_capacity(n);
        x.extend((0..end).map(|i| value * i as f64 / (end - 1) as f64));
        x.extend((1..=n - end).map(|i| value + rise * i as f64 / (n - end) as f64));
        columns.push(x);
    }
    columns.push(vec![1.; n]);
    columns
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}

fn piecewise(y: &[f64]) -> Vec<f64> {
    // Cyclic coordinate descent for Lasso with alpha=1 and no intercept.
    let alpha = y.len() as f64;
    if y.len() >= 10 {
        // All knot segments interpolate between centered observations. If
        // this bound on every |X_j' y| is below alpha, Lasso's solution is
        // identically zero. Avoid building a dense basis for small residuals.
        let bound = y.iter().map(|v| (v - y[0]).abs()).fold(1., f64::max);
        if bound * y.iter().map(|v| v.abs()).sum::<f64>() <= alpha {
            return vec![0.; y.len()];
        }
    }
    let x = basis(y);
    let norms: Vec<_> = x.iter().map(|col| dot(col, col)).collect();
    let mut w = vec![0.; x.len()];
    let mut r = y.to_vec();
    let tol = 0.001;
    for _ in 0..10_000 {
        let (mut change, mut largest) = (0.0_f64, 0.0_f64);
        for ((column, &norm), coeff) in x.iter().zip(&norms).zip(&mut w) {
            if norm == 0. {
                continue;
            }
            let z = dot(column, &r) + *coeff * norm;
            let next = z.signum() * (z.abs() - alpha).max(0.) / norm;
            let delta = next - *coeff;
            if delta != 0. {
                for (error, value) in r.iter_mut().zip(column) {
                    *error -= delta * value;
                }
            }
            change = change.max(delta.abs());
            largest = largest.max(next.abs());
            *coeff = next;
        }
        if largest == 0. {
            break;
        }
        if change < tol * largest {
            let dual = x.iter().map(|col| dot(col, &r).abs()).fold(alpha, f64::max);
            let scale = alpha / dual;
            let gap = (1. + scale * scale) * dot(&r, &r) / 2.
                + alpha * w.iter().map(|v| v.abs()).sum::<f64>()
                - scale * dot(&r, y);
            if gap < tol * dot(y, y) {
                break;
            }
        }
    }
    y.iter().zip(r).map(|(v, e)| 0.9 * (v - e)).collect()
}

struct Fourier {
    period: usize,
    design: DMatrix<f64>,
    projection: DMatrix<f64>,
}

impl Fourier {
    fn new(n: usize, period: usize, weighted: bool) -> Result<Self> {
        // All period-one harmonics collapse to the same constant. Solving
        // that rank-one system directly avoids amplifying roundoff in sin(2πt).
        if period == 1 {
            let mut projection =
                DMatrix::from_fn(1, n, |_, i| if weighted { (i + 1) as f64 } else { 1. });
            projection /= projection.sum();
            return Ok(Self {
                period,
                design: DMatrix::from_element(n, 1, 1.),
                projection,
            });
        }
        let order = match period {
            0..=9 => 5,
            10..=69 => 10,
            _ => 15,
        };
        let design = DMatrix::from_fn(n, order * 2, |i, j| {
            let angle = TAU * (j % order + 1) as f64 / period as f64 * (i + 1) as f64;
            if j < order {
                angle.cos()
            } else {
                angle.sin()
            }
        });
        let mut transpose = design.transpose();
        if weighted {
            for i in 0..n {
                transpose.column_mut(i).scale_mut((1 + i / period) as f64);
            }
        }
        // Short periods alias some harmonics, so solve using the
        // Moore-Penrose inverse once and reuse it across boosting rounds.
        let svd = (&transpose * &design).svd(true, true);
        let tol = svd.singular_values.max() * 1e-15;
        let projection = svd.pseudo_inverse(tol).map_err(str::to_string)? * transpose;
        Ok(Self {
            period,
            design,
            projection,
        })
    }

    fn estimate(&self, residual: &[f64]) -> Vec<f64> {
        let weights = &self.projection * DVector::from_column_slice(residual);
        (&self.design * weights).iter().map(|v| 0.9 * v).collect()
    }
}

fn smooth(y: &[f64], config: Config) -> Vec<f64> {
    if config.smooth {
        let mut ensemble = vec![0.; y.len()];
        for i in 1..=19 {
            let alpha = 0.05 * i as f64;
            let mut value = y[0];
            for (j, &v) in y.iter().enumerate() {
                value = alpha * v + (1. - alpha) * value;
                ensemble[j] += value;
            }
        }
        for v in &mut ensemble {
            *v /= 19.;
        }
        ensemble
    } else {
        let width = config.ma.unwrap_or(1) + 1;
        let mut out = y.to_vec();
        let mut sum = y.iter().take(width).sum::<f64>();
        for i in width..y.len() {
            sum += y[i] - y[i - width];
            out[i] = sum / width as f64;
        }
        out
    }
}

#[derive(Serialize, Deserialize)]
struct Tail {
    config: Config,
    logarithmic: bool,
    center: f64,
    scale: f64,
    level: f64,
    slope: f64,
    seasonal: Vec<f64>,
}

impl Tail {
    fn restore(&self, value: f64) -> f64 {
        if self.logarithmic {
            value.exp()
        } else {
            self.center + self.scale * value
        }
    }

    fn forecast(&self, h: usize, sigma: f64) -> Forecast {
        let mut out = Forecast::new(vec![0.; h], sigma);
        for i in 0..h {
            let base = self.level + self.slope * (i + 1) as f64;
            out.point[i] = self.restore(base + self.seasonal[i % self.seasonal.len()]);
            out.seasonal[i] = out.point[i] - self.restore(base);
        }
        out
    }
}

struct Round<'a> {
    target: &'a [f64],
    fitted: Vec<f64>,
    loss: f64,
}

impl Round<'_> {
    fn residuals(&self) -> Vec<f64> {
        self.target
            .iter()
            .zip(&self.fitted)
            .map(|(a, b)| a - b)
            .collect()
    }

    fn accept(&mut self, component: &[f64], penalty: f64) -> bool {
        let updated: Vec<_> = self
            .fitted
            .iter()
            .zip(component)
            .map(|(a, b)| a + b)
            .collect();
        let loss = self
            .target
            .iter()
            .zip(&updated)
            .map(|(v, m)| (v - m).powi(2))
            .sum::<f64>();
        if loss + penalty * self.loss >= self.loss {
            return false;
        }
        self.fitted = updated;
        self.loss = loss;
        true
    }
}

fn estimate(
    spec: &Spec,
    series: &[f64],
    config: Config,
    line_state: &mut Line,
) -> Result<(Tail, Vec<f64>)> {
    let n = series.len();
    let logarithmic = config.seasonal && series.iter().all(|v| *v > 0.);
    let (center, scale) = if logarithmic {
        (0., 1.)
    } else {
        (mean(series), variance(series).sqrt())
    };
    let mut tail = Tail {
        config,
        logarithmic,
        center,
        scale,
        level: 0.,
        slope: 0.,
        seasonal: vec![0.],
    };
    if n < 4 || series.iter().all(|v| *v == series[0]) {
        tail.logarithmic = false;
        tail.center = series[n - 1];
        tail.scale = 0.;
        return Ok((tail, vec![series[n - 1]; n]));
    }
    let y: Vec<_> = series
        .iter()
        .map(|v| {
            if logarithmic {
                v.ln()
            } else {
                (v - center) / scale
            }
        })
        .collect();
    let start = median(y.clone());
    let mut round = Round {
        target: &y,
        fitted: vec![start; n],
        loss: y.iter().map(|v| (v - start).powi(2)).sum(),
    };
    let mut trend = [start; 2];
    let mut harmonics = Vec::new();
    if config.seasonal {
        for &period in &spec.periods {
            harmonics.push(Fourier::new(n, period, config.weighted)?);
        }
        tail.seasonal = vec![0.; spec.periods.iter().max().copied().unwrap_or(1)];
    }
    // Six rounds give each trend learner several turns before smoothing.
    // Once each accepted update has already recorded the current minimum,
    // a further round begins with the same loss.
    for i in 0..spec.max_rounds.min(7) {
        let mut residual = round.residuals();
        if !harmonics.is_empty() {
            let season = &harmonics[i % harmonics.len()];
            let values = season.estimate(&residual);
            if round.accept(&values, 0.) {
                residual = round.residuals();
                let cycle = &values[n.saturating_sub(season.period)..];
                for (acc, value) in tail.seasonal.iter_mut().zip(cycle.iter().cycle()) {
                    *acc += value;
                }
            }
        }
        if i == 0 {
            line_state.robust.get_or_insert_with(|| {
                let var = variance(&residual);
                let cv = if logarithmic {
                    ((std::f64::consts::LN_10 * var - 1.) / 2.).exp()
                } else {
                    let avg = mean(&residual);
                    if avg == 0. {
                        var.sqrt()
                    } else {
                        var.sqrt() / avg
                    }
                };
                cv > 0.7
            });
        } else if i % 2 == 1 {
            let robust = line_state.robust.unwrap_or(false);
            let component = if robust || i == 1 {
                line(&residual, robust)
            } else {
                piecewise(&residual)
            };
            if round.accept(&component, 0.) {
                trend[0] += component[n - 2];
                trend[1] += component[n - 1];
                if i == 1 {
                    line_state.penalty = Some(1. - round.loss / (n as f64 * variance(&residual)));
                }
            }
        } else if i > 4 {
            let component = smooth(&residual, config);
            if round.accept(&component, 1e-4) {
                for v in &mut trend {
                    *v += component[n - 1];
                }
            }
        }
    }
    tail.level = trend[1];
    tail.slope = (trend[1] - trend[0]) * line_state.penalty.unwrap_or(1.).max(0.);
    let fitted = round.fitted.into_iter().map(|v| tail.restore(v)).collect();
    Ok((tail, fitted))
}

fn search(spec: &Spec, y: &[f64]) -> Result<(Config, Option<f64>)> {
    let period = spec.periods.iter().min().copied().unwrap_or(1);
    let configs = Config::candidates(period);
    let h = if spec.horizon == 0 { 6 } else { spec.horizon };
    let folds = (y.len().saturating_sub(4) / h).min(2);
    if folds == 0 {
        return Ok((configs[0], None));
    }
    let mut best = (configs[0], f64::INFINITY);
    for config in configs {
        let mut learner = Line::default();
        let mut score = 0.;
        for fold in 1..=folds {
            let cut = y.len() - fold * h;
            let (tail, _) = estimate(spec, &y[..cut], config, &mut learner)?;
            let forecast = tail.forecast(h, 0.);
            score += forecast
                .point
                .iter()
                .zip(&y[cut..cut + h])
                .map(|(f, v)| 2. * (v - f).abs() / (v + f + 1e-6).abs())
                .sum::<f64>()
                / h as f64;
        }
        score /= folds as f64;
        if score < best.1 {
            best = (config, score);
        }
    }
    Ok((best.0, Some(best.1)))
}

pub(super) fn fit(spec: &Spec, y: &[f64], old: Option<&State>) -> Result<Fit> {
    let (config, score) = if let Some(state) = old {
        (decode(state)?.config, state.params.first().copied())
    } else if spec.kind == "AutoMFLES" {
        search(spec, y)?
    } else {
        (
            Config {
                weighted: false,
                smooth: false,
                ma: None,
                seasonal: true,
            },
            None,
        )
    };
    let (tail, fitted) = estimate(spec, y, config, &mut Line::default())?;
    let state = State {
        selected: config.label(),
        params: score.into_iter().collect(),
        payload: bincode::serialize(&tail).map_err(|e| e.to_string())?,
        ..Default::default()
    };
    Ok(Fit::new(y, state, fitted))
}

fn decode(state: &State) -> Result<Tail> {
    bincode::deserialize(&state.payload).map_err(|e| e.to_string())
}

pub(super) fn predict(state: &State, h: usize) -> Result<Forecast> {
    Ok(decode(state)?.forecast(h, state.sigma))
}

#[cfg(test)]
mod tests {
    use super::{fit, line, piecewise, predict, Fourier, Spec, TAU};

    fn auto_mfles(periods: &[usize]) -> Spec {
        Spec {
            kind: "AutoMFLES".into(),
            periods: periods.to_vec(),
            max_rounds: 50,
            ..Default::default()
        }
    }

    #[test]
    fn short_or_constant_histories_skip_search_and_repeat_the_last_value() {
        let model = auto_mfles(&[1]);
        for (history, expected) in [(&[0., -1., 3.][..], 3.), (&[5.; 8], 5.), (&[0.; 8], 0.)] {
            let fitted = fit(&model, history, None).unwrap();
            let forecast = predict(&fitted.state, 10).unwrap();

            assert!(fitted.state.params.is_empty());
            assert_eq!(forecast.point, [expected; 10], "{history:?}");
            assert_eq!(forecast.seasonal, [0.; 10], "{history:?}");
        }
    }

    fn linear_trend() -> Vec<f64> {
        (0..21).map(|i| (3 * i + 2) as f64).collect()
    }

    #[test]
    fn robust_fit_recovers_the_line_despite_an_outlier() {
        let expected = linear_trend();
        let mut history = expected.clone();
        history[7] = -500.;

        assert_eq!(line(&history, true), expected);
    }

    #[test]
    fn shrinkage_removes_small_residuals_and_preserves_a_trend() {
        let trend = piecewise(&linear_trend());

        assert!(trend.iter().any(|&value| value > 0.));
        assert_eq!(piecewise(&[0.01; 96]), [0.; 96]);
        assert_eq!(piecewise(&[0.; 8]), [0.; 8]);
    }

    #[test]
    fn constant_harmonic_retains_ninety_percent_of_the_mean() {
        let history = [0., 0., 0., 10.];
        for (weighted, mean) in [(true, 4.), (false, 2.5)] {
            let projection = Fourier::new(history.len(), 1, weighted).unwrap();

            let component = projection.estimate(&history);

            assert_eq!(component.len(), history.len());
            for value in component {
                assert!(
                    (value - 0.9 * mean).abs() < 1e-14,
                    "weighted={weighted}: {value}"
                );
            }
        }
    }

    #[test]
    fn automatic_search_recovers_both_seasonal_cycles() {
        let model = Spec {
            horizon: 6,
            ..auto_mfles(&[4, 12])
        };
        let cycle: Vec<_> = (0..12)
            .map(|t| (t % 4) as f64 - (t as f64 * TAU / 12.).cos())
            .collect();

        let fitted = fit(&model, &cycle.repeat(5), None).unwrap();
        let forecast = predict(&fitted.state, cycle.len()).unwrap();

        assert_eq!(fitted.state.params.len(), 1);
        assert!(fitted.state.params[0].is_finite());
        assert_eq!(forecast.point.len(), cycle.len());
        for (actual, expected) in forecast.point.iter().zip(cycle) {
            assert!((actual - expected).abs() < 0.01, "{actual} != {expected}");
        }
    }
}
