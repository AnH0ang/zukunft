# Forecasting tutorials

Start with [monthly airline traffic](../getting-started/first-forecast.ipynb).
Each notebook includes the data loading code, the forecasts, and the results.
You can read the saved output or run the cells in order. For the source
files, see the [tutorial notebooks on GitHub](https://github.com/AnH0ang/zukunft/tree/main/docs/tutorials).

## Forecast airline traffic offline

The bundled [AirPassengers series](https://stat.ethz.ch/R-manual/R-devel/library/datasets/html/AirPassengers.html)
contains 144 monthly observations. Use the same 12 test months in each example.

1. [Make a first forecast](../getting-started/first-forecast.ipynb) and measure the error in passengers.
2. [Compare statistical models](statistical.ipynb) on three earlier years and test the winner on 1960.
3. [Compare sktime and statsmodels forecasts](external.ipynb) using the `sktime` and `statsmodels` extras.
4. [Check pretrained model inputs](pretrained.ipynb) before you download a checkpoint.

## Compare models on hourly data

Use four [M4 Hourly series](https://zenodo.org/records/4656589) to predict
the next 48 hours. Each tutorial uses the same test period.

| Tutorial | What you compare | Required extra |
| --- | --- | --- |
| [Choose a model for each series](backtesting.ipynb) | Yesterday's pattern and last week's pattern | None |
| [Fit LightGBM models](tabular.ipynb) | Direct and recursive forecasts | `gbm` |
| [Train NHITS on a CPU](neural.ipynb) | Predicted quantiles and observed coverage | `torch` |

## Forecast Australian tourism

Use four travel purposes from
[TourismSmall](https://nixtlaverse.nixtla.io/datasetsforecast/hierarchical.html)
to answer two different questions about totals.

- [Estimate an annual range](intervals.ipynb) by summing quarters within each simulated path.
- [Reconcile national and group forecasts](hierarchies.ipynb) so the forecasts add up each quarter.

## Plan weekly retail sales

Use [VN1 competition data](https://supchains.com/vn1-forecasting-competition/)
to predict sales over 13 weeks. Both examples use the `gbm` extra.

- [Compare price plans](scenarios.ipynb) for one product with recorded prices and hypothetical discounts.
- [Rebuild the top three VN1 ensembles](vn1.ipynb) across 15,053 series and compare the results with the archived submissions. Training can take more than 20 minutes on a CPU.

## Run the notebooks

Install the [extras](../reference/dependencies.md) for your tutorial
in the same Python environment as your Jupyter kernel. Add `plots` for
interactive charts. For example, to run the LightGBM tutorial, use
`python -m pip install "zukunft[gbm,plots]"`.

The first call to an external dataset loader downloads the archive.
Later runs use the [dataset cache](../how-to/datasets.ipynb).
