# How-to guides

Choose a task to find a runnable notebook. If you're new to zukunft,
[make a first forecast](../getting-started/first-forecast.ipynb) before
you use these guides. You can download the
[how-to notebooks on GitHub](https://github.com/AnH0ang/zukunft/tree/main/docs/how-to)
and run them in Jupyter.

## Prepare your data

| Task | Guide |
| --- | --- |
| Check a benchmark's source, holdout, and scoring rules | [Inspect a dataset](datasets.ipynb) |
| Account for a delayed report or a limited plan | [Set leads and delays](availability.ipynb) |
| Exclude stockouts and other unreliable observations | [Mask training targets](quality.ipynb) |
| Check whether a spike is unusual for the season | [Compare outlier detectors](detectors.ipynb) |
| Restore missing dates, fill nulls, and scale values | [Repair training history](prepare-history.ipynb) |
| Apply a reversible transformation | [Center a series on its median](transform.ipynb) |

## Build features

- [Create lags and rolling averages](features.ipynb) and check what the model can read.
- [Select time series features](calculators.ipynb) inside each validation fold.

## Evaluate and improve forecasts

| Task | Guide |
| --- | --- |
| Check which model ran and inspect its errors | [Diagnose a fitted model](diagnostics.ipynb) |
| Compare predictions, intervals, and residuals | [Plot forecasts](plots.ipynb) |
| Penalize a shortage more than a surplus | [Compare forecast costs](scores.ipynb) |
| Weight or stack several forecasts | [Combine models](ensemble.ipynb) |
| Assign a separate model to products with infrequent sales | [Route intermittent demand](routing.ipynb) |
| Select parameters without using test observations | [Tune a model](tuning.ipynb) |

## Reuse and extend models

- [Save a fit and scan predictions](persistence.ipynb) in Parquet files.
- [Implement and test a local model](model.ipynb) in Python or Polars.
