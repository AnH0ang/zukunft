//! Single-series kernels. Rows are ordered and partitioned by the caller.
mod advanced;
mod arima;
mod basic;
pub mod calculators;
mod ces;
mod ets;
pub mod garch;
mod intervals;
mod mfles;
mod mstl;
pub mod numerics;
mod sarima;
mod simulation;
mod smoothing;
mod tbats;
mod theta;

use serde::{Deserialize, Serialize};

pub type Result<T> = std::result::Result<T, String>;

/// Model configuration shared with the expression bridge.
#[derive(Debug, Deserialize, Default)]
#[serde(default)]
pub struct Spec {
    pub kind: String,
    pub periods: Vec<usize>,
    pub window: usize,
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
        let mut count = 0;
        let mut sse = 0.;
        for (observed, expected) in y.iter().zip(&fitted) {
            if expected.is_finite() {
                count += 1;
                sse += (observed - expected).powi(2);
            }
        }
        let df = match state.selected.as_str() {
            "HistoricAverage" => 1,
            _ => 0,
        };
        state.sigma = (sse / (count - df).max(1) as f64).sqrt();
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

/// A fit or fixed-parameter update, followed by any number of forecasts.
pub trait Model {
    fn fit(&self, y: &[f64], x: &[Vec<f64>], previous: Option<&State>) -> Result<Fit>;
    fn predict(&self, state: &State, h: usize, x: &[Vec<f64>]) -> Result<Forecast>;
}

impl Spec {
    fn period(&self) -> usize {
        self.periods.first().copied().unwrap_or(1)
    }
}

impl Model for Spec {
    fn fit(&self, y: &[f64], x: &[Vec<f64>], previous: Option<&State>) -> Result<Fit> {
        if y.is_empty() || y.iter().any(|v| !v.is_finite()) {
            return Err(
                "target must contain finite values; impute missing history before fitting".into(),
            );
        }
        if x.iter()
            .any(|col| col.len() != y.len() || col.iter().any(|v| !v.is_finite()))
        {
            return Err("known regressors must be complete and finite".into());
        }
        match self.kind.as_str() {
            "AutoCES" => ces::fit(self, y, previous),
            "AutoETS" | "Holt" | "HoltWinters" | "ARIMA" | "AutoARIMA" | "AutoRegressive"
            | "Theta" | "AutoTheta" | "MSTL" | "TBATS" | "AutoTBATS" | "MFLES" | "AutoMFLES" => {
                advanced::fit(self, y, x, previous)
            }
            "GARCH" | "ARCH" => garch::fit(self, y, previous),
            _ => basic::fit(self, y, previous),
        }
    }

    fn predict(&self, state: &State, h: usize, x: &[Vec<f64>]) -> Result<Forecast> {
        if x.iter()
            .any(|col| col.len() != h || col.iter().any(|v| !v.is_finite()))
        {
            return Err("known regressors must be complete and finite over the horizon".into());
        }
        if matches!(self.kind.as_str(), "GARCH" | "ARCH") {
            return Ok(garch::predict(self, state, h));
        }
        if self.kind == "AutoCES" {
            return Ok(ces::predict(self, state, h));
        }
        if !state.payload.is_empty() || self.kind == "AutoRegressive" || arima::supported(self) {
            return advanced::predict(self, state, h, x);
        }
        basic::predict(self, state, h)
    }
}
