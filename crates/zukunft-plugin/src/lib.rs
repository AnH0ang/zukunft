//! Polars owns grouping and threading. Each invocation sees one ordered series.
mod decline;
mod forecast;
mod probabilistic;
use polars::prelude::*;
use pyo3::prelude::*;
use pyo3_polars::derive::polars_expr;
use zukunft_core::{Model, Spec, State};

/// Bind each statistical operation to a stable Python expression name and
/// output schema. All models share the same ordered-series input and Spec.
macro_rules! export_model {
    ($($name:ident => $kernel:ident, $output:ident = $schema:ident;)+) => {
        $(
            #[polars_expr($output = $schema)]
            fn $name(inputs: &[Series], kwargs: Spec) -> PolarsResult<Series> {
                $kernel(inputs, kwargs)
            }
        )+
    };
}

export_model! {
    fit_model => fit_group, output_type_func = state_schema;
    fit_batch => fit_groups, output_type_func = state_schema;
    predict_model => predict_group, output_type_func_with_kwargs = native_schema;
    predict_batch => predict_groups, output_type_func = prediction_schema;
    propagate => simulate_paths, output_type = Float64;
}

fn error(message: String) -> PolarsError {
    polars_err!(ComputeError: "zukunft statistical kernel: {}", message)
}

fn values(series: &Series) -> PolarsResult<Vec<f64>> {
    Ok(series
        .f64()?
        .iter()
        .map(|x| x.unwrap_or(f64::NAN))
        .collect())
}

fn list_field(name: &str) -> Field {
    Field::new(name.into(), DataType::List(Box::new(DataType::Float64)))
}

fn list(name: &str, values: &[f64]) -> Series {
    let v: Float64Chunked = values.iter().map(|&x| x.is_finite().then_some(x)).collect();
    Series::new(name.into(), [v.into_series()])
}

type Lists = ListPrimitiveChunkedBuilder<Float64Type>;

fn lists(name: &str, n: usize) -> Lists {
    Lists::new(name.into(), n, n, DataType::Float64)
}

fn append(builder: &mut Lists, values: &[f64]) {
    builder.append_iter(values.iter().map(|&v| v.is_finite().then_some(v)));
}

fn state_schema(_inputs: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "state".into(),
        DataType::Struct(vec![
            Field::new("selected".into(), DataType::String),
            Field::new("sigma".into(), DataType::Float64),
            Field::new("loglik".into(), DataType::Float64),
            Field::new("aic".into(), DataType::Float64),
            list_field("params"),
            list_field("coefficients"),
            list_field("levels"),
            list_field("fitted"),
            Field::new("__state".into(), DataType::Binary),
        ]),
    ))
}

/// Delegate constrained minimization to SciPy, retaining the native likelihood
/// and state recursion. Bound handling in SLSQP affects small variance estimates.
fn fit_volatility(y: &[f64], spec: &Spec) -> PolarsResult<State> {
    use pyo3::types::{PyCFunction, PyDict};
    let [p, _, q] = spec.order;
    let model = zukunft_core::garch::Likelihood::new(y, p, q).map_err(error)?;
    let size = 1 + p + q;
    let params = Python::attach(|py| -> PyResult<Vec<f64>> {
        let fun = PyCFunction::new_closure(py, None, None, move |args, _| -> PyResult<f64> {
            let x = args.get_item(0)?.extract::<Vec<f64>>()?;
            Ok(model.loss(&x))
        })?;
        let stationarity = PyCFunction::new_closure(py, None, None, |args, _| -> PyResult<f64> {
            let x = args.get_item(0)?.extract::<Vec<f64>>()?;
            Ok(zukunft_core::garch::stationarity(&x))
        })?;
        let constraint = PyDict::new(py);
        constraint.set_item("type", "ineq")?;
        constraint.set_item("fun", stationarity)?;
        let kwargs = PyDict::new(py);
        kwargs.set_item("method", "SLSQP")?;
        kwargs.set_item("constraints", constraint)?;
        kwargs.set_item("bounds", vec![(1e-8, Option::<f64>::None); size])?;
        py.import("scipy.optimize")?
            .getattr("minimize")?
            .call((fun, vec![0.1; size]), Some(&kwargs))?
            .getattr("x")?
            .extract()
    })
    .map_err(|e| error(e.to_string()))?;
    Ok(State {
        params,
        ..Default::default()
    })
}

fn fit_group(inputs: &[Series], mut kwargs: Spec) -> PolarsResult<Series> {
    let y = values(&inputs[0])?;
    let (previous, x) = if inputs
        .last()
        .is_some_and(|s| s.dtype() == &DataType::Binary)
    {
        let last = inputs.len() - 1;
        (
            inputs[last]
                .binary()?
                .get(0)
                .map(State::decode)
                .transpose()
                .map_err(error)?,
            &inputs[1..last],
        )
    } else {
        (None, &inputs[1..])
    };
    // On a trend update, the integer index counts steps from this series'
    // original training date. All regressors arrive as Float64.
    let x = match x.split_last() {
        Some((index, regressors)) if index.dtype() == &DataType::Int64 => {
            kwargs.trend_offset = index.i64()?.min().unwrap_or_default();
            regressors
        }
        _ => x,
    };
    let x = x.iter().map(values).collect::<PolarsResult<Vec<_>>>()?;
    let start = if kwargs.differenced {
        y.iter().take_while(|v| v.is_nan()).count()
    } else {
        0
    };
    let x = if start > 0 {
        x.into_iter().map(|col| col[start..].to_vec()).collect()
    } else {
        x
    };
    let previous = if previous.is_none() && matches!(kwargs.kind.as_str(), "GARCH" | "ARCH") {
        Some(fit_volatility(&y[start..], &kwargs)?)
    } else {
        previous
    };
    let mut fit = kwargs
        .fit(&y[start..], &x, previous.as_ref())
        .map_err(error)?;
    if start > 0 {
        fit.fitted.splice(..0, std::iter::repeat_n(f64::NAN, start));
    }
    let fields = [
        Series::new("selected".into(), [fit.state.selected.as_str()]),
        Series::new("sigma".into(), [fit.state.sigma]),
        Series::new("loglik".into(), [fit.likelihood]),
        Series::new("aic".into(), [fit.aic]),
        list("params", &fit.state.params),
        list("coefficients", &fit.state.coefficients),
        list("levels", &fit.state.levels),
        list("fitted", &fit.fitted),
        Series::new("__state".into(), [fit.state.encode().map_err(error)?]),
    ];
    Ok(StructChunked::from_series("state".into(), 1, fields.iter())?.into_series())
}

// For short recursions, amortize the FFI and struct allocation over a batch.
// The Polars plan has already assembled an ordered list per series.
fn fit_groups(inputs: &[Series], kwargs: Spec) -> PolarsResult<Series> {
    let rows = inputs[0].list()?;
    let n = rows.len();
    let mut selected = Vec::with_capacity(n);
    let mut sigma = Vec::with_capacity(n);
    let mut likelihood = Vec::with_capacity(n);
    let mut aic = Vec::with_capacity(n);
    let mut states = Vec::with_capacity(n);
    let mut params = lists("params", n);
    let mut coefficients = lists("coefficients", n);
    let mut levels = lists("levels", n);
    let mut fitted = lists("fitted", n);
    for row in rows.amortized_iter() {
        let y = row.ok_or_else(|| error("missing training series".into()))?;
        let y = y.as_ref().f64()?;
        let slice = y.cont_slice().map_err(|_| {
            error("target must contain finite values; impute missing history before fitting".into())
        })?;
        let fit = kwargs.fit(slice, &[], None).map_err(error)?;
        states.push(fit.state.encode().map_err(error)?);
        selected.push(fit.state.selected);
        sigma.push(fit.state.sigma);
        likelihood.push(fit.likelihood);
        aic.push(fit.aic);
        params.append_slice(&fit.state.params);
        coefficients.append_slice(&fit.state.coefficients);
        append(&mut levels, &fit.state.levels);
        append(&mut fitted, &fit.fitted);
    }
    let fields = [
        Series::new("selected".into(), selected),
        Series::new("sigma".into(), sigma),
        Series::new("loglik".into(), likelihood),
        Series::new("aic".into(), aic),
        params.finish().into_series(),
        coefficients.finish().into_series(),
        levels.finish().into_series(),
        fitted.finish().into_series(),
        Series::new("__state".into(), states),
    ];
    Ok(StructChunked::from_series("state".into(), n, fields.iter())?.into_series())
}

fn prediction_schema(_inputs: &[Field]) -> PolarsResult<Field> {
    Ok(Field::new(
        "result".into(),
        DataType::Struct(vec![
            list_field("pred"),
            list_field("__sd"),
            list_field("seasonal"),
            list_field("covariates"),
        ]),
    ))
}

fn native_schema(_inputs: &[Field], kwargs: Spec) -> PolarsResult<Field> {
    let mut fields = vec![
        list_field("pred"),
        list_field("__sd"),
        list_field("seasonal"),
        list_field("covariates"),
    ];
    fields.extend((0..kwargs.quantiles.len()).map(|i| list_field(&format!("__q_{i}"))));
    Ok(Field::new("result".into(), DataType::Struct(fields)))
}

fn predict_group(inputs: &[Series], kwargs: Spec) -> PolarsResult<Series> {
    let bytes = inputs[0]
        .binary()?
        .get(0)
        .ok_or_else(|| error("no fitted state for series".into()))?;
    let state = State::decode(bytes).map_err(error)?;
    let x = inputs[1..]
        .iter()
        .map(values)
        .collect::<PolarsResult<Vec<_>>>()?;
    let f = kwargs.predict(&state, inputs[0].len(), &x).map_err(error)?;
    let mut fields = vec![
        list("pred", &f.point),
        list("__sd", &f.sd),
        list("seasonal", &f.seasonal),
        list("covariates", &f.covariates),
    ];
    for (i, &q) in kwargs.quantiles.iter().enumerate() {
        let name = format!("__q_{i}");
        if let Some(native) = f.quantiles.get(i) {
            fields.push(list(&name, native));
        } else {
            let z = numerics::normal_quantile(q);
            let bounds: Vec<_> = f
                .point
                .iter()
                .zip(&f.sd)
                .map(|(y, se)| y + z * se)
                .collect();
            fields.push(list(&name, &bounds));
        }
    }
    Ok(StructChunked::from_series("result".into(), 1, fields.iter())?.into_series())
}

fn predict_groups(inputs: &[Series], kwargs: Spec) -> PolarsResult<Series> {
    let n = inputs[0].len();
    let mut point = lists("pred", n);
    let mut sd = lists("__sd", n);
    let mut seasonal = lists("seasonal", n);
    let mut covariates = lists("covariates", n);
    for (bytes, len) in inputs[0].binary()?.iter().zip(inputs[1].u32()?.iter()) {
        let bytes = bytes.ok_or_else(|| error("no fitted state for series".into()))?;
        let state = State::decode(bytes).map_err(error)?;
        let h = len.ok_or_else(|| error("missing horizon".into()))? as usize;
        let f = kwargs.predict(&state, h, &[]).map_err(error)?;
        append(&mut point, &f.point);
        append(&mut sd, &f.sd);
        append(&mut seasonal, &f.seasonal);
        append(&mut covariates, &f.covariates);
    }
    let fields = [
        point.finish().into_series(),
        sd.finish().into_series(),
        seasonal.finish().into_series(),
        covariates.finish().into_series(),
    ];
    Ok(StructChunked::from_series("result".into(), n, fields.iter())?.into_series())
}

#[pyfunction]
fn smoothing(y: Vec<f64>, alpha: f64) -> PyResult<f64> {
    let model = Spec {
        kind: "SimpleExponentialSmoothing".into(),
        alpha: Some(alpha),
        ..Default::default()
    };
    let fit = model
        .fit(&y, &[], None)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(fit.state.levels[0])
}

#[pymodule]
fn _kernels(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    decline::register(m)?;
    forecast::register(m)?;
    probabilistic::register(m)?;
    m.add_function(wrap_pyfunction!(smoothing, m)?)
}

use zukunft_core::numerics;
#[derive(serde::Deserialize)]
struct Season {
    season: usize,
    #[serde(default)]
    max_diffs: usize,
}

#[polars_expr(output_type=Float64)]
fn boxcox_lambda(inputs: &[Series]) -> PolarsResult<Series> {
    let y = values(&inputs[0])?;
    if y.iter().any(|&v| v <= 0. || !v.is_finite()) {
        return Err(error("Box-Cox requires positive finite values".into()));
    }
    Ok(Series::new("lambda".into(), [numerics::boxcox_lambda(&y)]))
}

#[polars_expr(output_type=Float64)]
fn sample_entropy(inputs: &[Series]) -> PolarsResult<Series> {
    Ok(Series::new(
        "entropy".into(),
        [numerics::sample_entropy(&values(&inputs[0])?)],
    ))
}

#[polars_expr(output_type=UInt32)]
fn season_length(inputs: &[Series]) -> PolarsResult<Series> {
    Ok(Series::new(
        "season".into(),
        [numerics::period(&values(&inputs[0])?) as u32],
    ))
}

#[polars_expr(output_type=UInt32)]
fn ndiffs(inputs: &[Series], kwargs: Season) -> PolarsResult<Series> {
    let y = values(&inputs[0])?;
    let d = if kwargs.season <= 1 {
        numerics::ndiffs_kpss(&y, 0.05, kwargs.max_diffs)
    } else {
        numerics::nsdiffs_seas(&y, kwargs.season, kwargs.max_diffs)
    };
    Ok(Series::new("d".into(), [d as u32]))
}

#[polars_expr(output_type=Float64)]
fn stl_seasonal(inputs: &[Series], kwargs: Season) -> PolarsResult<Series> {
    let y = values(&inputs[0])?;
    let stl = numerics::STL::new(kwargs.season)
        .decompose(&y)
        .ok_or_else(|| error("STL requires two complete seasons".into()))?;
    Ok(Series::new("seasonal".into(), stl.seasonal))
}

#[polars_expr(output_type=Float64)]
fn calculate(
    inputs: &[Series],
    kwargs: zukunft_core::calculators::Calculator,
) -> PolarsResult<Series> {
    let y = values(&inputs[0])?;
    Ok(Series::new("value".into(), [kwargs.value(&y)]))
}

fn simulate_paths(inputs: &[Series], kwargs: Spec) -> PolarsResult<Series> {
    let bytes = inputs[0]
        .binary()?
        .get(0)
        .ok_or_else(|| error("missing simulation state".into()))?;
    let state = State::decode(bytes).map_err(error)?;
    let mut innovations = values(&inputs[1])?;
    kwargs.propagate(&state, &mut innovations).map_err(error)?;
    Ok(Series::new("error".into(), innovations))
}
