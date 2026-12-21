# Installation and optional dependencies

The distribution name and import name are both `zukunft`. Its runtime
dependencies are Polars 2.2 or newer, NumPy 2.1 or newer and SciPy 1.14.1
or newer. CPython 3.13 is the minimum version. The Rust plugin is included
in the platform wheel. Building from source needs the repository's Rust
toolchain and maturin.

An extra adds packages for one use case. For example, the installation
requirement `zukunft[gbm,plots]` combines the tabular learners and charts.
Statistical models, panel operations and evaluation use the core installation.

For a reproducible installation with model extras, use CPython 3.13.
The wheel smoke tests cover the core package on CPython 3.13, 3.14, and
3.15. CI runs the optional model tests on 3.13. The repository lock
selects PyTorch 2.11.0, which has no CPython 3.15 wheel. This affects
the `torch` extra and all local checkpoint models. A package installer
outside the locked environment can select other versions subject to
each upstream package's requirements.

| Extra | Libraries | Purpose |
| --- | --- | --- |
| `gbm` | scikit-learn, LightGBM, XGBoost, CatBoost | [Tabular models](../tutorials/tabular.ipynb) and their search spaces |
| `torch` | PyTorch, Lightning, Transformers | [Network training](../tutorials/neural.ipynb) |
| `tune` | Optuna | [Parameter search](../how-to/tuning.ipynb) |
| `plots` | Altair | [Interactive charts](api/plots.md) |
| `holidays` | holidays | [Calendar features](../how-to/features.ipynb) |

## Checkpoint and hosted models

The [model catalogue](models.md#pretrained-models) describes supported
inputs and intervals. The [checkpoint tutorial](../tutorials/pretrained.ipynb)
resolves those inputs without loading weights.

| Extra | Package | Model and runtime |
| --- | --- | --- |
| `chronos` | chronos-forecasting | Local Chronos pipelines |
| `timesfm` | timesfm with its torch extra, JAX, scikit-learn | Local TimesFM with regression for static and known inputs |
| `moirai` | uni2ts | [Moirai and Moirai 2 inference](#moirai-and-toto) |
| `tirex` | tirex-ts | Local TiRex |
| `toto` | toto-ts | [Local Toto inference](#moirai-and-toto) |
| `ttm` | granite-tsfm | Local Tiny Time Mixers |
| `flowstate` | granite-tsfm | Local FlowState |
| `timegpt` | nixtla | Hosted TimeGPT. Forecast requests transmit the selected observations to Nixtla |

A local model can obtain its weights from a hub or an existing checkpoint
directory. Hub access depends on the checkpoint's license and availability.
The optional runtimes have independent Python and package requirements.

The `timesfm` extra includes the CPU dependencies for the upstream
XReg regression step. With only the upstream `timesfm[torch]` installed,
the adapter reads the target alone unless both JAX and scikit-learn
are available. Use `fc.inputs(panel)` to check which columns the
forecaster passes to a checkpoint.

## Moirai and Toto

The published training environments for [uni2ts](https://pypi.org/project/uni2ts/2.0.0/)
and [toto-ts](https://pypi.org/project/toto-ts/0.2.0/) pin NumPy 1.x. The
zukunft extras install the dependencies used for inference on Python 3.13.
Install the checkpoint implementation separately. In a virtual environment,
choose the pair of commands for your model.

```sh
python -m pip install 'zukunft[moirai]'
python -m pip install --no-deps --target .model-code uni2ts==2.0.0
```

```sh
python -m pip install 'zukunft[toto]'
python -m pip install --no-deps --target .model-code toto-ts==0.2.0
```

Add the directory to the import path of the process that loads the model.
For example, run `PYTHONPATH=.model-code python forecast.py` on macOS or
Linux. In PowerShell, set `$env:PYTHONPATH = ".model-code"` before running
`python forecast.py`. Use a separate directory for each environment.
These combinations are tested with small local checkpoints for inference.
Training with the upstream projects has separate dependency requirements.
