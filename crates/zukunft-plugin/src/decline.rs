//! Native ARAR and decline curve kernels for ordered series.
use pyo3::{exceptions::PyValueError, prelude::*};
use zukunft_core::{arar, arps};

#[pyfunction]
#[pyo3(signature = (y, max_ar_depth, max_lag, safe))]
fn arar_fit(
    y: Vec<f64>,
    max_ar_depth: Option<usize>,
    max_lag: Option<usize>,
    safe: bool,
) -> PyResult<arar::Fit> {
    arar::fit(&y, max_ar_depth, max_lag, safe).map_err(PyValueError::new_err)
}

#[pyfunction]
fn arar_predict(
    y: Vec<f64>,
    coefficients: Vec<f64>,
    intercept: f64,
    sigma: f64,
    h: usize,
) -> (Vec<f64>, Vec<f64>) {
    arar::predict(&y, &coefficients, intercept, sigma, h)
}

#[pyfunction]
fn arps_curves(t: Vec<f64>, params: Vec<Vec<f64>>, cumulative: bool) -> PyResult<Vec<Vec<f64>>> {
    arps::curves(&t, &params, cumulative).map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(arar_fit, m)?)?;
    m.add_function(wrap_pyfunction!(arar_predict, m)?)?;
    m.add_function(wrap_pyfunction!(arps_curves, m)?)
}
