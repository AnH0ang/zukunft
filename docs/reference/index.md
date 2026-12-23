# Guide and reference index

Find a worked example and the corresponding Python API by task.
For a list of modules, see the [API reference](api/index.md).
For the columns a method returns, see [DataFrame schemas](schemas.md).

## Prepare a panel

| Task | Guide | API |
| --- | --- | --- |
| Load data and inspect the test period | [Datasets and caching](../how-to/datasets.ipynb) | [Dataset loaders](api/datasets.md) |
| Identify a series and its time grid | [Use your own data](../getting-started/your-data.md) | [`Panel`](api/zukunft.md#zukunft.Panel) |
| Set leads and reporting delays | [Column availability](../how-to/availability.ipynb) | [`Panel.as_of`](api/zukunft.md#zukunft.Panel.as_of) |
| Find missing dates | [Check the time grid](../how-to/prepare-history.ipynb) | [`Panel.validate`](api/zukunft.md#zukunft.Panel.validate) |
| Exclude unreliable training labels | [Data quality](../how-to/quality.ipynb) | [`censor`](api/preprocessing.md#zukunft.preprocessing.censor), [`mask`](api/preprocessing.md#zukunft.preprocessing.mask) |
| Flag unusual observations | [Compare detectors](../how-to/detectors.ipynb) | [Outliers](api/outliers.md) |
| Fill gaps and scale observations | [Prepare training data](../how-to/prepare-history.ipynb) | [Preprocessing](api/preprocessing.md) |
| Transform the target and restore its units | [Custom transforms](../how-to/transform.ipynb) | [Transforms](api/transforms.md) |
| Add lags, rolling averages, and calendar inputs | [Build features](../how-to/features.ipynb) | [`Panel.featurize`](api/zukunft.md#zukunft.Panel.featurize) |
| Select summaries inside validation folds | [Select features](../how-to/calculators.ipynb) | [Time series calculations](api/ts.md) |

## Fit models and generate forecasts

The [model catalog](models.md) lists supported inputs and interval methods.
The [installation guide](dependencies.md) lists the packages each family needs.

| Task | Guide | API |
| --- | --- | --- |
| Fit once and reuse a model | [First forecast](../getting-started/first-forecast.ipynb) | [`Forecaster`](api/zukunft.md#zukunft.Forecaster), [`Fitted`](api/zukunft.md#zukunft.Fitted) |
| Choose a model family | [Forecasting tutorials](../tutorials/index.md) | [Models](api/models.md) |
| Estimate intervals and simulate totals | [Passenger demand](../tutorials/intervals.ipynb) | [Uncertainty](api/uncertainty.md), [`Fitted.sample`](api/zukunft.md#zukunft.Fitted.sample) |
| Change assumptions about future inputs | [Passenger scenarios](../tutorials/scenarios.ipynb) | [Scenarios](api/scenarios.md) |
| Make a total agree with its parts | [Tourism forecasts](../tutorials/hierarchies.ipynb) | [`Hierarchy`](api/zukunft.md#zukunft.Hierarchy), [Adjustments](api/adjustments.md) |
| Save a fitted model or write forecasts to disk | [Persistence](../how-to/persistence.ipynb) | [`Fitted.save`](api/zukunft.md#zukunft.Fitted.save) |
| Implement and test a model | [Custom models](../how-to/model.ipynb) | [Testing helpers](api/testing.md) |

## Evaluate and improve a forecast

| Task | Guide | API |
| --- | --- | --- |
| Choose a validation schedule | [Backtest retail sales](../tutorials/backtesting.ipynb) | [Splits](api/splits.md), [`backtest`](api/zukunft.md#zukunft.backtest) |
| Compare the costs of forecast errors | [Choose a metric](../how-to/scores.ipynb) | [Metrics](api/metrics.md), [`evaluate`](api/zukunft.md#zukunft.evaluate) |
| Check fit status and residuals | [Model diagnostics](../how-to/diagnostics.ipynb) | [`Fitted.report`](api/zukunft.md#zukunft.Fitted.report) |
| Plot predictions and accuracy | [Diagnostic charts](../how-to/plots.ipynb) | [Plots](api/plots.md) |
| Learn weights and combine predictions | [Ensembles](../how-to/ensemble.ipynb) | [`combine`](api/zukunft.md#zukunft.combine), [`override`](api/zukunft.md#zukunft.override) |
| Assign a model to each series | [Routing rules](../how-to/routing.ipynb) | [`Routed`](api/zukunft.md#zukunft.Routed) |
| Search for model parameters | [Tune with Optuna](../how-to/tuning.ipynb) | [Search spaces](api/spaces.md), [`tune`](api/zukunft.md#zukunft.tune) |
