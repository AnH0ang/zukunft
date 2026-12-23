# Forecasting glossary

## Data and time

| Term | Meaning |
| --- | --- |
| Panel | A table of observations with a time column, series keys, a target, a frequency, and optional inputs. |
| Series | Observations for one combination of keys, such as a product at a store. |
| Target | The numeric value you want to forecast, such as monthly passenger traffic. |
| Frequency | The time between consecutive observations. For monthly data, use `"1mo"`. |
| Season | The number of steps in a recurring pattern. A yearly cycle in monthly data has 12 steps. |
| Cutoff | The last time a forecast can use the target. |
| Horizon | The number of future steps you request with `h`. |
| Step | The distance in periods from the cutoff. With a December cutoff, January is step 1 on a monthly grid. |
| Role | The rule that determines when you can use a column. The roles are `target`, `static`, `known`, and `observed`. |
| Lead | How many steps in advance you know an input, such as a planned price. |
| Delay | How many steps you wait for an observation, such as a visitor count. |
| Lag | The distance back to an earlier observation. A lag of 12 months refers to the same month a year earlier. |

See [column availability](../explanation/availability.md) for examples
of how the cutoff affects lags.

## Models and predictions

| Term | Meaning |
| --- | --- |
| Baseline | A forecast you use for comparison, such as repeating last year's values. |
| Forecaster | A set of named models and the steps for fitting them and making predictions. |
| Local model | A model that learns separately from each series. |
| Global model | A model that learns from multiple series together. |
| Estimator | A regression model that a tabular strategy trains on features. |
| Feature | A model input, such as a lag, a rolling average, or a calendar month. |
| Fitted state | Parameters, weights, or scores a model learns from the training data. |
| Point forecast | A single prediction for one future time, in the `pred` column. |
| Prediction interval | A range between two predicted percentiles for a given step. |
| Sample path | One simulated sequence of future values. The `sample` column identifies the sequence. |
| Scenario | A named change to future inputs that you evaluate with the same fitted model. |
| Reconciliation | An adjustment that makes forecasts for groups agree with their totals. |

## Evaluation

| Term | Meaning |
| --- | --- |
| Backtest | A simulation of past forecasts using only the information available at each cutoff. |
| Fold | One training cutoff and the period you score after it. |
| Gap | The number of steps you skip between the training cutoff and the first step you score. |
| Stride | The number of steps between consecutive validation cutoffs. |
| Holdout | Observations you set aside to test a forecast. |
| Mean absolute error (MAE) | The average absolute difference between the forecast and the actual value, in the target's units. |
| Mean absolute scaled error (MASE) | The absolute error divided by the average absolute seasonal change in the training data, then averaged across predictions. |
| Coverage | The fraction of observations that fall within their prediction intervals. |

See the [backtesting tutorial](../tutorials/backtesting.ipynb) for an
example with weekly sales. The [metrics API](api/metrics.md) lists the
available scores.
