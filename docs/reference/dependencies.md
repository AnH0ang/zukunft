# Install zukunft

Use Python 3.13 or later. The core package includes statistical models,
state-space models, Polars features, backtesting, and evaluation. The
prebuilt wheels include the Rust extension.

## Install the core package

In your Python environment, run the following command.

```shell
python -m pip install zukunft
```

If you manage your project with uv, run `uv add zukunft` instead.

## Check the installation

Run this example in the same environment. It uses data that comes with
zukunft, so you can run it offline.

```python
import zukunft as zk

data = zk.datasets.air_passengers()
print(data.train.cutoff, data.h)
```

<!--pytest-codeblocks:expected-output-->
```text
1959-12-01 12
```

The cutoff is December 1959, and the test period covers 12 months.
[Make your first forecast](../getting-started/first-forecast.ipynb) with these data.

## Add optional packages

Include the extras you need in brackets. For example, to train a
regression model and draw charts, run the following command.

```shell
python -m pip install "zukunft[gbm,plots]"
```

| Extra | Packages | Example |
| --- | --- | --- |
| `plots` | Altair | [Plot forecasts and errors](../how-to/plots.ipynb) |
| `gbm` | scikit-learn, LightGBM, XGBoost, CatBoost | [Train regression models](../tutorials/tabular.ipynb) |
| `torch` | PyTorch, Lightning, Transformers | [Train NHITS](../tutorials/neural.ipynb) |
| `tune` | Optuna | [Tune a model](../how-to/tuning.ipynb) |
| `holidays` | holidays | [Build calendar features](../how-to/features.ipynb) |

If you run an example in Jupyter, install the package in the environment
that runs your kernel. Restart the kernel after changing packages.

## Pretrained models

You can [inspect the inputs for a checkpoint](../tutorials/pretrained.ipynb)
with the core package. To run inference, install the extra for your model.

| Extra | Packages | Use |
| --- | --- | --- |
| `chronos` | chronos-forecasting | Run Chronos locally |
| `timesfm` | TimesFM with PyTorch, JAX, scikit-learn | Run TimesFM locally with optional regression inputs |

Model weights are separate from the Python packages. Specify a local
checkpoint or allow the model to download its weights the first time
you run it. Check the terms for the checkpoint you choose.

For TimesFM, JAX and scikit-learn enable regression with static and known
inputs. The `timesfm` extra includes both. Use
[`Forecaster.inputs`](api/zukunft.md#zukunft.Forecaster.inputs) to check
which columns your model uses.

## Check Python compatibility

The core package requires Polars 2.2 or later, NumPy 2.1 or later,
SciPy 1.14.1 or later, attrs 25.4 or later, and cattrs 25.3 or later.
Your package manager installs these dependencies.

Optional packages have their own Python requirements. If you use the
repository lockfile with PyTorch, choose Python 3.13. For instructions
on compiling the extension, see [Build from source](../development/index.md#contributing).
