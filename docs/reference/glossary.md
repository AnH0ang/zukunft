# Glossary

## Data and time

| Term | Meaning |
| --- | --- |
| Panel | Long frame with declared series keys, time column, target, frequency and column roles |
| Series | All timestamps for one combination of key values |
| Role | Availability of a column, declared as static, known, observed or target |
| Frequency | Distance between successive timestamps on the regular grid |
| Length | Number of periods or an equivalent duration. Four weeks contain 28 periods on a daily grid |
| Cutoff | Last timestamp a given forecast can read for its target |
| Horizon | Number of future steps requested, written `h` |
| Step | Distance from the cutoff in periods. The first future period is step one |
| Lead | Number of future steps through which a known input remains available |
| Delay | Number of recent steps unavailable for an observed column |
| Lag | Offset from the time of a feature row to an earlier value of the target or an observed input |
| Clamp | Increase in lag distance needed to respect the information available at prediction time |

The [availability explanation](../explanation/availability.md) illustrates the
interaction of leads, delays and lags.

## Fitting and forecasting

| Term | Meaning |
| --- | --- |
| Forecaster | Procedure that can fit models and produce forecasts, including `Forecaster`, `Tuned` and `Routed` |
| Model | Named statistical, tabular, neural, pretrained or combined specification |
| Estimator | Regressor wrapped by a tabular model |
| Kernel | Rust expression plugin that performs a numerical calculation inside a Polars query |
| Bind | Resolve a specification against a panel schema before training |
| Stage | Operation in preprocessing, model transforms, uncertainty or adjustments |
| State | Parameters or scores learned from history and exposed as a [state frame](schemas.md#fitted-state) |
| Fold | One training cutoff and its evaluation period |
| Gap | Unscored steps between the training cutoff and the first validation step |
| Stride | Distance between successive validation cutoffs |
| Sample | One possible sequence of future values |
| Scenario | Named edit to available future inputs, evaluated with fixed fitted parameters |
| Reconciliation | Adjustment that makes forecasts consistent with sums defined by a hierarchy |
