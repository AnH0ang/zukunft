//! Single-series kernels. Rows are ordered and partitioned by the caller.
pub mod arar;
pub mod ardl;
mod arima;
pub mod arps;
mod autoregressive;
mod basic;
mod bats;
pub mod calculators;
mod ces;
mod ets;
pub mod garch;
mod intervals;
pub mod kalman;
mod mfles;
mod model;
mod mstl;
pub mod numerics;
pub mod probabilistic;
pub mod prophet;
mod sarima;
mod smoothing;
pub mod stl;
mod tbats;
mod theta;
mod trend;

pub use model::Model;
use serde::{Deserialize, Serialize};

pub type Result<T> = std::result::Result<T, String>;

/// Model configuration shared with the expression bridge.
#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct Spec {
    pub kind: String,
    pub periods: Vec<usize>,
    pub window: usize,
    pub degree: usize,
    pub with_intercept: bool,
    pub box_cox_bounds: Option<[f64; 2]>,
    pub use_box_cox: Option<bool>,
    pub use_trend: Option<bool>,
    pub use_damped_trend: Option<bool>,
    pub use_arma_errors: bool,
    pub trend_offset: i64,
    pub n_knots: usize,
    pub extrapolation: String,
    pub value: Option<f64>,
    pub alpha: Option<f64>,
    pub beta: Option<f64>,
    pub gamma: Option<f64>,
    pub phi: Option<f64>,
    pub initial_level: Option<f64>,
    pub initial_trend: Option<f64>,
    pub method: String,
    pub order: [usize; 3],
    pub seasonal_order: [usize; 3],
    pub lags: Vec<usize>,
    pub model: String,
    pub error_type: String,
    pub max_models: usize,
    pub max_rounds: usize,
    pub differenced: bool,
    pub defer_fitted: bool,
    pub horizon: usize,
    pub quantiles: Vec<f64>,
}

/// Fitted parameters and recursion state, separate from the training residuals.
/// Backend-specific numeric arrays are packed in payload.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct State {
    pub n: usize,
    pub selected: String,
    pub params: Vec<f64>,
    pub coefficients: Vec<f64>,
    pub sigma: f64,
    pub levels: Vec<f64>,
    pub drift: f64,
    pub seasonals: Vec<Vec<f64>>,
    pub payload: Vec<u8>,
}

impl State {
    pub fn encode(&self) -> Result<Vec<u8>> {
        bincode::serialize(self).map_err(|e| e.to_string())
    }
    pub fn decode(bytes: &[u8]) -> Result<Self> {
        bincode::deserialize(bytes).map_err(|e| e.to_string())
    }
}

pub struct Fit {
    pub state: State,
    pub fitted: Vec<f64>,
    pub likelihood: Option<f64>,
    pub aic: Option<f64>,
}

impl Fit {
    fn new(y: &[f64], mut state: State, fitted: Vec<f64>) -> Self {
        state.n = y.len();
        let mut count: usize = 0;
        let mut sse = 0.;
        for (observed, expected) in y.iter().zip(&fitted) {
            if expected.is_finite() {
                count += 1;
                sse += (observed - expected).powi(2);
            }
        }
        let df = match state.selected.as_str() {
            "HistoricAverage" => 1,
            "SeasonalAverage" => state.levels.len(),
            "PolynomialTrend" | "SplineTrend" => state.params.len(),
            _ => 0,
        };
        state.sigma = (sse / count.saturating_sub(df).max(1) as f64).sqrt();
        let likelihood = (count > 0 && sse > 0.).then(|| {
            -0.5 * count as f64 * ((std::f64::consts::TAU * sse / count as f64).ln() + 1.)
        });
        Self {
            state,
            fitted,
            likelihood,
            aic: None,
        }
    }
}

pub struct Forecast {
    pub point: Vec<f64>,
    pub sd: Vec<f64>,
    pub seasonal: Vec<f64>,
    pub covariates: Vec<f64>,
    pub quantiles: Vec<Vec<f64>>,
}

impl Forecast {
    fn new(point: Vec<f64>, sigma: f64) -> Self {
        let n = point.len();
        Self {
            point,
            sd: vec![sigma; n],
            seasonal: vec![0.; n],
            covariates: vec![0.; n],
            quantiles: Vec::new(),
        }
    }
}

impl Spec {
    fn period(&self) -> usize {
        self.periods.first().copied().unwrap_or(1)
    }
}
