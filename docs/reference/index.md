# Feature guide

Use the [public API directory](api/index.md) to look up a function, class,
property or method. Start with the [first forecast](../getting-started/first-forecast.ipynb)
to run a complete example on the bundled monthly passenger series.
The [installation guide](dependencies.md) lists the optional packages.

## Prepare a panel

| Task | Working example | Reference |
| --- | --- | --- |
| Load competition data, generate a test panel or inspect the split | [Datasets](../how-to/datasets.ipynb) | [Dataset catalogue and loaders](api/datasets.md) |
| Define keys, timestamps, targets and column roles | [Availability](../how-to/availability.ipynb) | [Panel](api/zukunft.md#zukunft.Panel), [Roles](api/zukunft.md#zukunft.Roles) |
| Validate a grid, profile historical data or locate missing values | [Data quality](../how-to/quality.ipynb) | [Validation](api/zukunft.md#zukunft.Panel.validate), [profile](api/zukunft.md#zukunft.Panel.profile) |
| Flag outliers by level, seasonal residuals or local behavior | [Detectors](../how-to/detectors.ipynb) | [Outlier detectors](api/outliers.md) |
| Fill gaps, impute, censor, mask or derive columns | [Prepare history](../how-to/prepare-history.ipynb) | [Preprocessing](api/preprocessing.md) |
| Scale, difference, transform or remove trend and seasonality | [Custom and built-in transforms](../how-to/transform.ipynb) | [Reversible transforms](api/transforms.md) |
| Compute lags, rolling and expanding statistics, cross-series summaries, Fourier terms and holidays | [Build features](../how-to/features.ipynb) | [Feature evaluation](../technical/features.md), [featurize](api/zukunft.md#zukunft.Panel.featurize) |
| Aggregate time-series descriptors or select predictors with a target | [Calculators and selection](../how-to/calculators.ipynb) | [Individual expressions and feature sets](api/ts.md) |

## Fit models and generate forecasts

Compare input roles and interval support in the [model catalogue](models.md).
All model constructors and their settings appear in the [model API](api/models.md).

| Task | Working example | Reference |
| --- | --- | --- |
| Fit once, forecast directly or reuse a fitted model | [First forecast](../getting-started/first-forecast.ipynb) | [Forecaster](api/zukunft.md#zukunft.Forecaster), [Fitted](api/zukunft.md#zukunft.Fitted) |
| Choose baselines, smoothing, ARIMA, intermittent demand, seasonal or volatility models | [Statistical forecasts](../tutorials/statistical.ipynb) | [Statistical algorithms](../technical/models.md) |
| Train recursive, direct, blocked or multi-output regressors | [Tabular models](../tutorials/tabular.ipynb) | [Estimator execution](../technical/learning.md) |
| Choose and train a network with a loss, scaler and validation schedule | [Neural networks](../tutorials/neural.ipynb) | [Network options](api/models.md) |
| Load checkpoints or configure hosted inference | [Pretrained adapters](../tutorials/pretrained.ipynb) | [Backend requirements](dependencies.md#checkpoint-and-hosted-models) |
| Inspect model inputs, training frames, in-sample predictions, residuals, components, importance and fallback | [Model diagnostics](../how-to/diagnostics.ipynb) | [Model reports](api/zukunft.md#zukunft.Fitted.report) |
| Choose quantiles, calibrate intervals and simulate independent or joint paths | [Intervals and paths](../tutorials/intervals.ipynb) | [Uncertainty](api/uncertainty.md), [sample](api/zukunft.md#zukunft.Fitted.sample) |
| Compare future inputs with the base forecast | [Scenarios](../tutorials/scenarios.ipynb) | [Scenario operations](api/scenarios.md) |
| Reconcile groups, enforce nonnegative results and aggregate paths | [Hierarchies](../tutorials/hierarchies.ipynb) | [Hierarchy](api/zukunft.md#zukunft.Hierarchy), [adjustments](api/adjustments.md) |
| Save, restore, update observations, restrict keys or stream batches | [Persistence](../how-to/persistence.ipynb) | [Execution and storage](../technical/lifecycle.md) |

## Evaluate and improve a forecast

| Task | Working example | Reference |
| --- | --- | --- |
| Hold out observations or backtest expanding, rolling or custom cutoffs | [Backtesting](../tutorials/backtesting.ipynb) | [Splits](api/splits.md), [backtest](api/zukunft.md#zukunft.backtest) |
| Join observations, score point and quantile forecasts and choose winners | [Metrics and scores](../how-to/scores.ipynb) | [Metric definitions](api/metrics.md), [evaluate](api/zukunft.md#zukunft.evaluate) |
| Estimate fit counts, combine predictions, stack models and apply overrides | [Combining models](../how-to/ensemble.ipynb) | [Cost planning](api/zukunft.md#zukunft.explain), [combine](api/zukunft.md#zukunft.combine), [override](api/zukunft.md#zukunft.override) |
| Route series to models by a rule or historical performance | [Routing](../how-to/routing.ipynb) | [Routed forecasters](api/zukunft.md#zukunft.Routed) |
| Define an objective, sample hyperparameters and refit the winning model | [Tuning](../how-to/tuning.ipynb) | [Search spaces](api/spaces.md), [tune](api/zukunft.md#zukunft.tune) |
| Plot history, diagnostics, predictions and accuracy | [Visualization](../how-to/plots.ipynb) | [All charts](api/plots.md) |
| Add a local or global model and test leakage and transforms | [Custom models](../how-to/model.ipynb) | [Protocols and batch windows](api/zukunft.md), [testing helpers](api/testing.md) |

The [frame schemas](schemas.md) give the columns and keys used at each
stage. The [technical details](../technical/index.md) show how data moves
between those stages. See [benchmark results](../benchmarks/results.ipynb)
for timing and accuracy and the [verification report](../development/verification.md)
for reference tolerances and limitations.
