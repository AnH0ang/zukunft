# Forecasting tutorials

Each tutorial includes code and saved results. You can run each notebook
on its own. To follow along, [install zukunft](../reference/dependencies.md),
download the notebook at the top of the tutorial, and open it in Jupyter.

## Forecast airline traffic

Start with the monthly AirPassengers dataset that comes with the package.
All four notebooks run offline. Install `zukunft[plots]` to draw the charts
in the first three. The fourth uses only the core package.

1. [Make your first forecast](../getting-started/first-forecast.ipynb).
   Repeat last year's counts and measure the error on 1960.
2. [Compare statistical models](statistical.ipynb).
   Use three earlier years to choose a model before you score the test year.
3. [Estimate prediction intervals](intervals.ipynb).
   Check monthly coverage and simulate a range for the annual total.
4. [Choose a seasonal model](seasonal-models.ipynb).
   Compare BATS, ARAR, Prophet, and component forecasts.

## Try other models on the same data

| Question | Tutorial | Installation |
| --- | --- | --- |
| Should the February forecast use the January prediction? | [Compare direct and recursive forecasts](tabular.ipynb) | `zukunft[gbm,plots]` |
| How does changing a planning assumption affect the forecast? | [Compare passenger scenarios](scenarios.ipynb) | `zukunft[gbm,plots]` |
| How often does a neural network's interval cover the actual count? | [Train NHITS on a CPU](neural.ipynb) | `zukunft[torch,plots]` |
| Which columns can a checkpoint use? | [Inspect Chronos and TimesFM inputs](pretrained.ipynb) | `zukunft[plots]` for the chart. [Model extras](../reference/dependencies.md#pretrained-models) for inference. |

## Forecast multiple series

These notebooks download public datasets on the first run. Subsequent
runs use the [local dataset cache](../how-to/datasets.ipynb).

| Dataset | Forecasting task | Installation |
| --- | --- | --- |
| VN2 | [Choose a model for each of 599 store and product pairs](backtesting.ipynb) | Core, with optional `plots` |
| TourismSmall | [Make four travel purposes add up to the national total](hierarchies.ipynb) | Core, with optional `plots` |
| VN1 | [Rebuild three competition ensembles](vn1.ipynb) and score 15,053 sales series | `zukunft[gbm,plots]` |

For a specific task such as handling missing dates, choosing a metric,
or saving a model, [find a how-to guide](../reference/index.md).
