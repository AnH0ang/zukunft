# Installation and optional dependencies

The distribution name and import name are both `zukunft`. Its runtime
dependencies are Polars 2.2+, NumPy 2.1+, SciPy 1.14.1+, attrs 25.4+ and
cattrs 25.3+. CPython 3.13 is the minimum version. The Rust plugin is included
in the platform wheel. Building from source needs the repository's Rust
toolchain and maturin.

An extra adds packages for one use case. For example, the installation
requirement `zukunft[gbm,plots]` combines the tabular learners and charts.
Statistical models, panel operations and evaluation use the core installation.

For a reproducible installation with model extras, use CPython 3.13.
CI runs the core suite and Linux wheel smoke tests on 3.13. Outside the
locked environment, an installer may select other versions subject to
each upstream package's requirements.

| Extra | Libraries | Purpose |
| --- | --- | --- |
| `gbm` | scikit-learn, LightGBM, XGBoost, CatBoost | [Tabular models](../tutorials/tabular.ipynb) and their search spaces |
| `jax` | JAX, Flax, Optax, safetensors, huggingface-hub | [Network training](../tutorials/neural.ipynb) |
| `tune` | Optuna | [Parameter search](../how-to/tuning.ipynb) |
| `plots` | Altair | [Interactive charts](api/plots.md) |
| `holidays` | holidays | [Calendar features](../how-to/features.ipynb) |

For local neural training, run `python -m pip install "zukunft[jax]"` or
`uv sync --extra jax` in a checkout. The default installation supports CPU
training. GPU training requires a JAX installation for the target accelerator.
`TimeLLM` reads a GPT-2 checkpoint in safetensors format from a directory or
the Hugging Face Hub.

## Pretrained models

The [model catalogue](models.md#pretrained-models) describes supported
inputs and intervals. The [checkpoint tutorial](../tutorials/pretrained.ipynb)
resolves those inputs without loading weights.

| Extra | Package | Model and runtime |
| --- | --- | --- |
| `chronos` | chronos-forecasting | Local Chronos pipelines |
| `timesfm` | timesfm with its torch extra, JAX, scikit-learn | Local TimesFM with regression for static and known inputs |

A local model can obtain its weights from a hub or an existing checkpoint
directory. Hub access depends on the checkpoint's license and availability.
The optional runtimes have independent Python and package requirements.
The repository lock selects PyTorch 2.11.0 for these adapters, which has
no CPython 3.15 wheel.

The `timesfm` extra includes the CPU dependencies for the upstream
XReg regression step. With only the upstream `timesfm[torch]` installed,
the adapter reads the target alone unless both JAX and scikit-learn
are available. Use `fc.inputs(panel)` to check which columns the
forecaster passes to a checkpoint.
