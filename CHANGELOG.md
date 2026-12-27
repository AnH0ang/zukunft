# Changelog

## [0.2.2](https://github.com/AnH0ang/zukunft/compare/v0.2.1...v0.2.2) (2026-12-27)


### Bug fixes

* stabilize numerical forecasts and restore reference CI ([#67](https://github.com/AnH0ang/zukunft/issues/67)) ([318c8a0](https://github.com/AnH0ang/zukunft/commit/318c8a07b9a38f0d85b402d732d4c89d11ddde13))

## [0.2.1](https://github.com/AnH0ang/zukunft/compare/v0.2.0...v0.2.1) (2026-12-27)


### Enhancements

* expand forecasting models, diagnostics and reconciliation ([#63](https://github.com/AnH0ang/zukunft/issues/63)) ([5a68906](https://github.com/AnH0ang/zukunft/commit/5a6890602aa217c06c195506c38220edaed45e0a))


### Documentation

* Add author ([2635cce](https://github.com/AnH0ang/zukunft/commit/2635ccedd2f178d5fe77ab68ef4188b9371ef6a7))
* add README highlights and runnable forecasting examples ([#54](https://github.com/AnH0ang/zukunft/issues/54)) ([4f7705b](https://github.com/AnH0ang/zukunft/commit/4f7705bfd64a2f0fa75432267466049d502f01b0))
* explain all public forecasting models and cite their methods ([#65](https://github.com/AnH0ang/zukunft/issues/65)) ([b28d2ac](https://github.com/AnH0ang/zukunft/commit/b28d2ac8b2b499c6bcffa41c5b31c629e4af1f88))
* format README examples with Ruff ([#56](https://github.com/AnH0ang/zukunft/issues/56)) ([93d7868](https://github.com/AnH0ang/zukunft/commit/93d7868e95006c31ef1484acfede5bcc187cd31c))
* replace the forecasting guides from [#57](https://github.com/AnH0ang/zukunft/issues/57) with [#58](https://github.com/AnH0ang/zukunft/issues/58) ([#64](https://github.com/AnH0ang/zukunft/issues/64)) ([8b26304](https://github.com/AnH0ang/zukunft/commit/8b2630484302ae6ffd24d156da5d268411f3a70d))
* reproduce the top three VN1 forecasting ensembles ([#50](https://github.com/AnH0ang/zukunft/issues/50)) ([2012ad9](https://github.com/AnH0ang/zukunft/commit/2012ad938fc2f11e6093edd8b20bcd38d4bc1e8b))
* rewrite forecasting guides around real datasets ([#57](https://github.com/AnH0ang/zukunft/issues/57)) ([ca2a2a7](https://github.com/AnH0ang/zukunft/commit/ca2a2a74c09ee9c11350581e2b4de78ca0961315))
* run notebooks manually and publish saved outputs ([#52](https://github.com/AnH0ang/zukunft/issues/52)) ([60d58da](https://github.com/AnH0ang/zukunft/commit/60d58dadb3c5ff9556a97075a26280202d9afa7f))

## 0.2.0

- **Breaking change.** Forecasting types now use attrs. The shared `Spec`
  base class was removed. Loading saved models requires format 2. If you
  saved a model with 0.1.0, refit and save it again with 0.2.0.
- **Breaking change.** Removed the FlowState, Moirai, TimeGPT, TiRex,
  Toto and TTM integrations and their installation extras. Chronos and
  TimesFM remain available.
- Fixed forecast plots that combined series sharing a color. Single-step
  forecasts now show intervals and actuals for each model, and calibration
  plots show the full reference line even for a single quantile.
- Added interactive forecast plots to the guides and tutorials and
  generated the API reference from the package's public exports.

## 0.1.0

- Requires Python 3.13 or newer. The native extension uses the CPython 3.13
  stable ABI. Core dependencies start at Polars 2.2, NumPy 2.1 and SciPy 1.14.1.
- Added [benchmarks](https://anh0ang.github.io/zukunft/benchmarks/results/)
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
