# Glossary

## Data and time

| Term | Definition |
| --- | --- |
| Panel | A table with one observation per series and timestamp, plus the names and roles of the columns. |
| Series | Observations for one combination of keys, such as a product and a store. |
| Target | The quantity you want to forecast. The examples often call this column `y`. |
| Frequency | The time between adjacent rows of a series, such as one hour or one calendar month. |
| Cutoff | The last time a forecast can use target observations. |
| Horizon | The number of future periods to predict. The argument `h` sets the horizon. |
| Step | A forecast's distance from the cutoff in periods. The first prediction has step 1. |
| Season | The number of periods in a repeating cycle. For a yearly cycle in monthly data, `season=12`. |
| Lag | The distance between a feature row and an earlier observation. |
| Lead | How many future periods a known input covers. |
| Delay | How many periods pass before an observation becomes available. |

The [column availability example](../explanation/availability.md) shows
how a delay changes the value a lag can read.

## Models and predictions

| Term | Definition |
| --- | --- |
| Forecaster | A specification for fitting models and producing predictions. |
| Local model | A model that learns separate parameters for each series. |
| Global model | A model that learns shared parameters across series. |
| Estimator | A regression model that a tabular forecasting strategy fits to features and targets. |
| State | Parameters or scores a model or transform learns from its training history. |
| Baseline | A forecast you use for comparison, such as last year's value for the same month. |
| Prediction interval | A range between two predicted quantiles for one future observation. |
| Sample path | One simulated sequence of future values with a common `sample` identifier. |
| Scenario | A set of changes to future inputs that you evaluate with the same fitted parameters. |
| Reconciliation | An adjustment that makes forecasts agree across levels of a hierarchy. |

## Evaluation

| Term | Definition |
| --- | --- |
| Holdout | Observations you set aside to evaluate forecasts. |
| Backtest | A simulation of forecasts at earlier cutoffs using the history available at each cutoff. |
| Fold | One training cutoff and its evaluation period. |
| Gap | The number of steps you skip between the training cutoff and the first scored prediction. |
| Stride | The number of periods between successive cutoffs. |
| Mean absolute error (MAE) | The average absolute difference between forecasts and observations, in the target's units. |
| Mean absolute scaled error (MASE) | The mean absolute error divided by the in-sample error of a naive or seasonal naive baseline. |
| Coverage | The fraction of observations that fall inside a prediction interval. |
| Leakage | Use of information that was unavailable when you would have made the forecast. |
