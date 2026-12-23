//! Python bindings for dense, already aligned training and prediction windows.
use pyo3::{exceptions::PyValueError, prelude::*};
use zukunft_core::{
    ardl,
    kalman::{Prior, System},
};

type Matrices = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>);
type Pair = (Vec<f64>, Vec<f64>);

#[pyfunction]
#[pyo3(signature = (matrices, intercepts, prior, observations, steps, burn, store))]
#[allow(clippy::too_many_arguments)]
fn kalman(
    py: Python<'_>,
    matrices: Matrices,
    intercepts: Pair,
    prior: Pair,
    observations: Option<Vec<f64>>,
    steps: usize,
    burn: usize,
    store: bool,
) -> PyResult<(f64, Pair, Pair)> {
    let (transition, design, state_cov, obs_cov) = matrices;
    let (state_intercept, obs_intercept) = intercepts;
    let (mean, covariance) = prior;
    let system = System {
        transition,
        design,
        state_cov,
        obs_cov,
        state_intercept,
        obs_intercept,
    };
    let out = py
        .detach(|| {
            system.run(
                Prior { mean, covariance },
                observations.as_deref(),
                steps,
                burn,
                store,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        out.loss,
        (out.fitted, out.variance),
        (out.next.mean, out.next.covariance),
    ))
}

#[pyfunction]
fn ardl_fit(
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    lags: usize,
    order: usize,
    trend: &str,
    causal: bool,
) -> PyResult<(Vec<f64>, Vec<f64>, f64)> {
    ardl::fit(&y, &x, lags, order, trend, causal).map_err(PyValueError::new_err)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn ardl_predict(
    coefficients: Vec<f64>,
    y: Vec<f64>,
    x: Vec<Vec<f64>>,
    lags: usize,
    order: usize,
    trend: &str,
    causal: bool,
    h: usize,
) -> PyResult<Pair> {
    ardl::predict(&coefficients, &y, &x, lags, order, trend, causal, h)
        .map_err(PyValueError::new_err)
}

#[pyfunction]
fn stl_seasonal(y: Vec<f64>, season: usize, inner: usize, outer: usize) -> PyResult<Vec<f64>> {
    zukunft_core::stl::seasonal(&y, season, inner, outer).map_err(PyValueError::new_err)
}

#[pyfunction]
fn stl_components(
    y: Vec<f64>,
    season: usize,
    seasonal: usize,
    inner: usize,
    outer: usize,
) -> PyResult<Pair> {
    zukunft_core::stl::components(&y, season, seasonal, inner, outer).map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(prophet_step, m)?)?;
    m.add_function(wrap_pyfunction!(kalman, m)?)?;
    m.add_function(wrap_pyfunction!(stl_seasonal, m)?)?;
    m.add_function(wrap_pyfunction!(stl_components, m)?)?;
    m.add_function(wrap_pyfunction!(ardl_fit, m)?)?;
    m.add_function(wrap_pyfunction!(ardl_predict, m)?)
}

#[pyfunction]
fn prophet_step(
    py: Python<'_>,
    columns: Vec<Vec<f64>>,
    y: Vec<f64>,
    scales: Vec<f64>,
    tau: f64,
    variance: f64,
) -> PyResult<Vec<f64>> {
    py.detach(|| zukunft_core::prophet::fit(&columns, &y, &scales, tau, variance))
        .map_err(PyValueError::new_err)
}
