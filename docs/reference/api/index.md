# API reference

The examples use `import zukunft as zk`. For a task and its worked
example, see the [guide and reference index](../index.md). For result
columns and types, see [DataFrame schemas](../schemas.md).

## Data and features

| Module | Purpose |
| --- | --- |
| [`zk`](zukunft.md) | Define panels, build features, fit models, and evaluate forecasts |
| [`zk.datasets`](datasets.md) | Load benchmark datasets and inspect their training and test periods |
| [`zk.outliers`](outliers.md) | Flag unusual observations |
| [`zk.preprocessing`](preprocessing.md) | Fill gaps and prepare training data |
| [`zk.transforms`](transforms.md) | Transform values and restore forecasts to the original units |
| [`zk.ts`](ts.md) | Summarize time series and select predictors |

## Models and forecasts

| Module | Purpose |
| --- | --- |
| [`zk.models`](models.md) | Configure forecasting models and combine predictions |
| [`zk.uncertainty`](uncertainty.md) | Estimate intervals and simulate paths |
| [`zk.scenarios`](scenarios.md) | Compare forecasts under different assumptions |
| [`zk.adjustments`](adjustments.md) | Apply constraints and reconcile forecasts |

## Evaluation and diagnostics

| Module | Purpose |
| --- | --- |
| [`zk.splits`](splits.md) | Define training and validation periods |
| [`zk.metrics`](metrics.md) | Score predictions and intervals |
| [`zk.plots`](plots.md) | Plot series, forecasts, and diagnostics |
| [`zk.spaces`](spaces.md) | Define parameter ranges for tuning |
| [`zk.testing`](testing.md) | Check custom models, transforms, and data leakage |
