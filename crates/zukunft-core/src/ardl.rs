//! Conditional least squares for autoregressive distributed lag models.
use crate::Result;
use nalgebra::{DMatrix, DVector};

struct Design {
    trend: usize,
    lags: usize,
    order: usize,
    first_x_lag: usize,
    width: usize,
}

impl Design {
    fn new(
        n: usize,
        x: &[Vec<f64>],
        lags: usize,
        order: usize,
        trend: &str,
        causal: bool,
    ) -> Result<Self> {
        let trend = match trend {
            "n" => 0,
            "c" => 1,
            "ct" => 2,
            "ctt" => 3,
            _ => return Err("Invalid ARDL trend".into()),
        };
        if lags.max(order) >= n {
            return Err("ARDL requires more observations than the maximum lag".into());
        }
        let columns = x.first().map_or(0, Vec::len);
        if (order > 0 && columns == 0) || (causal && order == 0) {
            return Err("Invalid ARDL regressor lag order".into());
        }
        if x.iter()
            .any(|row| row.len() != columns || row.iter().any(|v| !v.is_finite()))
        {
            return Err("ARDL requires a rectangular matrix of finite regressors".into());
        }
        let first_x_lag = usize::from(causal);
        let width = trend + lags + columns * (order + 1 - first_x_lag);
        Ok(Self {
            trend,
            lags,
            order,
            first_x_lag,
            width,
        })
    }

    fn row(&self, t: usize, y: &[f64], x: &[Vec<f64>], row: &mut Vec<f64>) {
        let time = (t + 1) as f64;
        row.extend_from_slice(&[1., time, time * time][..self.trend]);
        row.extend(y[t - self.lags..t].iter().rev());
        if let Some(first) = x.first() {
            for (col, _) in first.iter().enumerate() {
                row.extend((self.first_x_lag..=self.order).map(|lag| x[t - lag][col]));
            }
        }
    }
}

/// Return OLS coefficients, one-step predictions and innovation standard deviation.
pub fn fit(
    y: &[f64],
    x: &[Vec<f64>],
    lags: usize,
    order: usize,
    trend: &str,
    causal: bool,
) -> Result<(Vec<f64>, Vec<f64>, f64)> {
    if (!x.is_empty() && x.len() != y.len()) || y.iter().any(|v| !v.is_finite()) {
        return Err("ARDL requires aligned, finite observations".into());
    }
    let design = Design::new(y.len(), x, lags, order, trend, causal)?;
    let start = lags.max(order);
    let n = y.len() - start;
    if design.width > n {
        return Err("ARDL has more regressors than observations after lagging".into());
    }
    let mut fitted = vec![f64::NAN; start];
    let coefficients = if design.width == 0 {
        fitted.resize(y.len(), 0.);
        Vec::new()
    } else {
        let mut rows = Vec::with_capacity(n * design.width);
        for t in start..y.len() {
            design.row(t, y, x, &mut rows);
        }
        let matrix = DMatrix::from_row_slice(n, design.width, &rows);
        let svd = matrix.clone().svd(true, true);
        let cutoff = 1e-15 * svd.singular_values.max();
        let beta = svd.solve(&DVector::from_column_slice(&y[start..]), cutoff)?;
        fitted.extend((&matrix * &beta).iter());
        beta.as_slice().to_vec()
    };
    let sse: f64 = y[start..]
        .iter()
        .zip(&fitted[start..])
        .map(|(a, b)| (a - b).powi(2))
        .sum();
    // statsmodels ARDL counts observations after the target lags when
    // scaling innovations, even when regressors need a longer warmup.
    let sigma = (sse / (y.len() - lags) as f64).sqrt();
    Ok((coefficients, fitted, sigma))
}

/// Forecast recursively and propagate unit innovation variance through the AR lags.
#[allow(clippy::too_many_arguments)]
pub fn predict(
    coefficients: &[f64],
    y: &[f64],
    x: &[Vec<f64>],
    lags: usize,
    order: usize,
    trend: &str,
    causal: bool,
    h: usize,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let design = Design::new(y.len(), x, lags, order, trend, causal)?;
    if coefficients.len() != design.width || (!x.is_empty() && x.len() != y.len() + h) {
        return Err("ARDL coefficients or regressor rows do not match the forecast".into());
    }
    let ar = &coefficients[design.trend..design.trend + lags];
    let mut path = y.to_vec();
    let mut row = Vec::with_capacity(design.width);
    let mut impulse = Vec::with_capacity(h);
    let mut scale = Vec::with_capacity(h);
    let mut variance = 0.;
    for step in 0..h {
        row.clear();
        design.row(path.len(), &path, x, &mut row);
        path.push(coefficients.iter().zip(&row).map(|(a, b)| a * b).sum());
        let response: f64 = if step == 0 {
            1.
        } else {
            ar.iter()
                .zip(impulse.iter().rev())
                .map(|(a, b)| a * b)
                .sum()
        };
        impulse.push(response);
        variance += response * response;
        scale.push(variance.sqrt());
    }
    Ok((path.split_off(y.len()), scale))
}
