# Reference

Use the [API reference](api/index.md) to look up parameters, return types,
and methods. The [glossary](glossary.md) defines forecasting terms.

## Data and models

| Subject | Reference |
| --- | --- |
| Python versions and optional packages | [Installation options](dependencies.md) |
| Dataset metadata, training views, and test frames | [Datasets](api/datasets.md) |
| Series keys, time, target, and frequency | [Panel](api/zukunft.md#zukunft.Panel) |
| Supported inputs and prediction intervals by model | [Model catalog](models.md) |
| Equivalents in sktime, statsmodels and Nixtla | [Forecasting libraries](forecasting-libraries.md) |
| Forecast horizon, fallback models, and adjustments | [Forecaster](api/zukunft.md#zukunft.Forecaster) |
| Prediction, sampling, and saved parameters | [Fitted](api/zukunft.md#zukunft.Fitted) |

## Output columns

| Result | Schema |
| --- | --- |
| Predictions, quantiles, and simulated paths | [Forecasts](schemas.md#forecasts) |
| Validation, missing values, and input requirements | [Planning and data quality](schemas.md#planning-and-data-quality) |
| Fit status, residuals, components, and importance | [Fitted reports](schemas.md#fitted-reports) |
| Learned parameters and calibration errors | [Fitted state](schemas.md#fitted-state) |
| Scores, selected models, and tuning trials | [Evaluation and search](schemas.md#evaluation-and-search) |
