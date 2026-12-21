# Changelog

## Unreleased

- Migrated all 36 local neural models to JAX, Flax and Optax. Install
  `zukunft[jax]` for training and refit any models saved with PyTorch.
  New snapshots store Flax variables in MessagePack format.
- TimeLLM now loads GPT-2 checkpoints from `config.json` and
  `model.safetensors`. The fitted model includes the frozen weights.

## 0.1.0

- Requires Python 3.13 or newer. The native extension uses the CPython 3.13
  stable ABI. Core dependencies start at Polars 2.2, NumPy 2.1 and SciPy 1.14.1.
- Added an interactive [ASV benchmark report](https://anh0ang.github.io/zukunft/benchmarks/results/)
  comparing zukunft with StatsForecast, MLForecast, NeuralForecast and tsfresh.
- Matched tsfresh 0.22.0 spectral kurtosis and absolute maxima. The efficient
  preset now has 784 expressions. Spectral summaries and Welch power
  estimates use fast Fourier transforms.
- Added typed Polars panels, cutoff and availability rules, lag features,
  preprocessing stages, reversible transformations and dataset loaders.
- Added local statistical forecasting with a Rust expression plugin, three
  tabular strategies, neural training, pretrained adapters and combinations.
- Added joint regression and seasonal terms to ARIMA, with StatsForecast
  CSS-ML estimation by default and Gaussian maximum likelihood available
  through `method="ml"`. Both methods support native prediction intervals.
- Added optional fixed starting levels and slopes to Holt and Holt-Winters.
  An explicit `phi` applies geometric trend damping as in R's forecast package.
  Estimated damping follows the StatsForecast convention.
- Added backtesting, scoring, calibration, path sampling, hierarchy
  reconciliation, scenarios, tuning, routing and Altair charts.
- Added fitted model storage, reference fixtures, integration tests and
  executable documentation.
- Stabilized TBATS initialization and inverse Box-Cox intervals across
  platforms. Matched native ARCH and GARCH variance calculations for
  both generations of SciPy's SLSQP solver.
- Reduced the cost of recursive feature updates and repeated backtest
  validation. Direct models can reuse features already computed on
  masked future rows.
- Aligned training windows, scaling, losses and the NHITS, NBEATS,
  PatchTST and TFT training runs with NeuralForecast.
