# Install zukunft

Use Python 3.13 or later. The core package includes statistical models,
Polars panel operations, evaluation metrics, and the AirPassengers dataset.

## Install the core package

Run the following command in your Python environment.

```shell
python -m pip install zukunft
```

If you use uv to manage a project, run `uv add zukunft`.

Check that Python can load the package and read the bundled data.

```shell
python -c "import zukunft as zk; print(zk.datasets.air_passengers().h)"
```

The command prints `12`, the number of months in the test set. You can now
[forecast airline traffic](../getting-started/first-forecast.ipynb).

## Add optional packages

To run a notebook with charts and LightGBM, install both extras in the
environment that runs your Jupyter kernel.

```shell
python -m pip install "zukunft[gbm,plots]"
```

Choose the extras you need. With uv, use `uv add "zukunft[gbm,plots]"`.

| Extra | Libraries | Use |
| --- | --- | --- |
| `plots` | Altair | [Interactive charts](../how-to/plots.ipynb) |
| `gbm` | scikit-learn, LightGBM, XGBoost, CatBoost | [Tabular models](../tutorials/tabular.ipynb) |
| `torch` | PyTorch, Lightning, Transformers | [Network training](../tutorials/neural.ipynb) |
| `tune` | Optuna | [Parameter search](../how-to/tuning.ipynb) |
| `holidays` | holidays | [Calendar features](../how-to/features.ipynb) |
| `statsmodels` | statsmodels | [State-space models, ARDL and STL forecasts](models.md#optional-forecasting-libraries) |
| `sktime` | sktime | [Clone an sktime forecaster](../tutorials/external.ipynb) |

Use Python 3.13–3.15 with the sktime extra. Some sktime estimators have
additional dependencies. Install those in the same environment as zukunft.

For a source checkout with model extras, use Python 3.13 to match the
project environment. Optional libraries have their own Python version
requirements. If you need to compile the extension, follow the
[source build instructions](../development/index.md#contributing).

## Pretrained models

[Check the model inputs](../tutorials/pretrained.ipynb) before you download
weights. To run inference locally, install the extra for your checkpoint.

| Extra | Libraries | Supported inputs |
| --- | --- | --- |
| `chronos` | chronos-forecasting | Target and, for supported checkpoints, known and observed columns |
| `timesfm` | timesfm with PyTorch, JAX, scikit-learn | Target, static columns, and known columns |

Pass a checkpoint directory to reuse local weights. If you specify a hub
identifier, the first fit can download weights. Access depends on the
checkpoint's license and availability.

TimesFM needs JAX and scikit-learn to use additional inputs. If you install
only the upstream `timesfm[torch]` package, check the columns with
`fc.inputs(panel)` before you fit the model.
