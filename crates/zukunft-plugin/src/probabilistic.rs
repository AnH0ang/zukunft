//! Python bindings for hierarchical sample permutations.
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyfunction]
fn permute_samples(
    py: Python<'_>,
    draws: Vec<f64>,
    ranks: Vec<f64>,
    groups: Vec<usize>,
    n: usize,
) -> PyResult<Vec<f64>> {
    py.detach(|| zukunft_core::probabilistic::permute_samples(draws, &ranks, &groups, n))
        .map_err(PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(permute_samples, m)?)
}
